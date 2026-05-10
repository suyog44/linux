// SPDX-License-Identifier: GPL-2.0
/*
 * DAMON-driven ARM64 contiguous PTE folding.
 *
 * DAMON gives:
 *   - hot/cold tracking
 *   - region access frequency
 *   - adaptive monitoring
 *
 * ARM64 contpte gives:
 *   - partial TLB compression via the contiguous bit (PTE_CONT)
 *   - lower page-walk overhead for naturally aligned runs
 *   - cheaper alternative to THP (no page split, no compaction churn)
 *
 * Combined: hot, sequential regions identified by DAMON are pushed through
 * the architecture's __contpte_try_fold() helper, which performs the
 * eligibility checks (single-folio coverage, PFN/prot match, no special
 * mappings) and the break-before-make sequence so CPU TLB maintenance and
 * the contpte state machine stay coherent.
 *
 * The kernel's normal fault paths already attempt folding via set_ptes(),
 * but PTEs that were faulted in one-at-a-time and never went through a
 * batched set_ptes() install never get folded.  This module identifies hot
 * such regions and re-folds them.
 */

#define pr_fmt(fmt) "damon-contpte: " fmt

#include <linux/damon.h>
#include <linux/init.h>
#include <linux/kernel.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/pid.h>
#include <linux/sched.h>
#include <linux/sched/mm.h>
#include <linux/slab.h>
#include <linux/spinlock.h>

#include <asm/pgtable.h>
#include <asm/pgtable-hwdef.h>

static struct damon_ctx *damon_contpte_ctx;
static DEFINE_MUTEX(damon_contpte_lock);
static int damon_contpte_attached_pid;

static unsigned int min_nr_accesses = 5;
module_param(min_nr_accesses, uint, 0644);
MODULE_PARM_DESC(min_nr_accesses,
	"Minimum DAMON nr_accesses for a region to be folded (default 5)");

static unsigned long damon_contpte_total_folded;
module_param_named(total_folded, damon_contpte_total_folded, ulong, 0444);
MODULE_PARM_DESC(total_folded,
	"Cumulative number of CONT_PTE attempts that produced a fold");

/*
 * Try to fold a single CONT_PTE_SIZE virtual run starting at @addr.  Caller
 * must hold mmap_read_lock(mm); @addr must be CONT_PTE_SIZE aligned and
 * the [@addr, @addr + CONT_PTE_SIZE) range must lie entirely within a VMA
 * that is already screened for special-mapping flags.
 *
 * Returns 1 if the fold attempt observably installed a CONT_PTE entry, 0
 * otherwise.  __contpte_try_fold() does all eligibility checks (single
 * folio, PFN alignment, prot match) and the break-before-make sequence
 * itself, so we just feed it the first PTE and re-read it afterwards to
 * see whether it took.
 */
static int damon_contpte_try_fold(struct mm_struct *mm, pmd_t *pmd,
				  unsigned long addr)
{
	pte_t *first_ptep;
	spinlock_t *ptl;
	pte_t pte;
	int folded = 0;

	first_ptep = pte_offset_map_lock(mm, pmd, addr, &ptl);
	if (!first_ptep)
		return 0;

	pte = ptep_get(first_ptep);
	if (!pte_present(pte) || pte_cont(pte) || pte_special(pte))
		goto unlock;

	__contpte_try_fold(mm, addr, first_ptep, pte);

	pte = ptep_get(first_ptep);
	if (pte_cont(pte))
		folded = 1;

unlock:
	pte_unmap_unlock(first_ptep, ptl);
	return folded;
}

static int damon_contpte_fold_region(struct mm_struct *mm,
				     unsigned long start, unsigned long end)
{
	unsigned long addr = ALIGN(start, CONT_PTE_SIZE);
	unsigned long stop = ALIGN_DOWN(end, CONT_PTE_SIZE);
	int folded = 0;

	while (addr < stop) {
		struct vm_area_struct *vma;
		pgd_t *pgd;
		p4d_t *p4d;
		pud_t *pud;
		pmd_t *pmd, pmdval;

		vma = find_vma(mm, addr);
		if (!vma)
			break;
		if (addr < vma->vm_start) {
			addr = ALIGN(vma->vm_start, CONT_PTE_SIZE);
			continue;
		}
		if (addr + CONT_PTE_SIZE > vma->vm_end) {
			addr = ALIGN(vma->vm_end, CONT_PTE_SIZE);
			continue;
		}
		if (vma->vm_flags &
		    (VM_HUGETLB | VM_PFNMAP | VM_IO | VM_MIXEDMAP)) {
			addr = ALIGN(vma->vm_end, CONT_PTE_SIZE);
			continue;
		}

		pgd = pgd_offset(mm, addr);
		if (pgd_none(*pgd) || pgd_bad(*pgd))
			goto next;
		p4d = p4d_offset(pgd, addr);
		if (p4d_none(*p4d) || p4d_bad(*p4d))
			goto next;
		pud = pud_offset(p4d, addr);
		if (pud_none(*pud) || pud_bad(*pud))
			goto next;
		pmd = pmd_offset(pud, addr);
		pmdval = pmdp_get_lockless(pmd);
		if (pmd_none(pmdval) || pmd_leaf(pmdval) ||
		    pmd_bad(pmdval))
			goto next;

		folded += damon_contpte_try_fold(mm, pmd, addr);
next:
		addr += CONT_PTE_SIZE;
	}
	return folded;
}

static int damon_contpte_after_aggregation(struct damon_ctx *ctx)
{
	struct damon_target *t;
	struct damon_region *r;
	struct task_struct *task;
	struct mm_struct *mm;
	int folded = 0;

	damon_for_each_target(t, ctx) {
		if (!t->pid)
			continue;
		task = get_pid_task(t->pid, PIDTYPE_PID);
		if (!task)
			continue;
		mm = get_task_mm(task);
		put_task_struct(task);
		if (!mm)
			continue;

		mmap_read_lock(mm);
		damon_for_each_region(r, t) {
			if (r->nr_accesses < min_nr_accesses)
				continue;
			folded += damon_contpte_fold_region(mm, r->ar.start,
							    r->ar.end);
		}
		mmap_read_unlock(mm);
		mmput(mm);
	}

	if (folded) {
		damon_contpte_total_folded += folded;
		pr_debug("folded %d cont-pte runs (cumulative %lu)\n",
			 folded, damon_contpte_total_folded);
	}
	return 0;
}

/* Caller must hold damon_contpte_lock and the kdamond must be stopped. */
static void damon_contpte_drop_targets(struct damon_ctx *ctx)
{
	struct damon_target *t, *next;

	damon_for_each_target_safe(t, next, ctx) {
		if (t->pid)
			put_pid(t->pid);
		damon_destroy_target(t);
	}
}

static int damon_contpte_do_attach(int pid)
{
	struct damon_target *t;
	struct pid *pidp;
	int err;

	pidp = find_get_pid(pid);
	if (!pidp)
		return -ESRCH;

	mutex_lock(&damon_contpte_ctx->kdamond_lock);
	if (damon_contpte_ctx->kdamond) {
		mutex_unlock(&damon_contpte_ctx->kdamond_lock);
		put_pid(pidp);
		return -EBUSY;
	}
	mutex_unlock(&damon_contpte_ctx->kdamond_lock);

	damon_contpte_drop_targets(damon_contpte_ctx);

	t = damon_new_target();
	if (!t) {
		put_pid(pidp);
		return -ENOMEM;
	}
	t->pid = pidp;
	damon_add_target(damon_contpte_ctx, t);

	err = damon_start(&damon_contpte_ctx, 1, true);
	if (err)
		damon_contpte_drop_targets(damon_contpte_ctx);
	return err;
}

static int damon_contpte_do_detach(void)
{
	int err;

	mutex_lock(&damon_contpte_ctx->kdamond_lock);
	if (!damon_contpte_ctx->kdamond) {
		mutex_unlock(&damon_contpte_ctx->kdamond_lock);
		damon_contpte_drop_targets(damon_contpte_ctx);
		return 0;
	}
	mutex_unlock(&damon_contpte_ctx->kdamond_lock);

	err = damon_stop(&damon_contpte_ctx, 1);
	if (err)
		return err;

	damon_contpte_drop_targets(damon_contpte_ctx);
	return 0;
}

static int damon_contpte_pid_set(const char *val,
				 const struct kernel_param *kp)
{
	int new_pid, err;

	err = kstrtoint(val, 0, &new_pid);
	if (err)
		return err;
	if (new_pid < 0)
		return -EINVAL;

	mutex_lock(&damon_contpte_lock);
	err = damon_contpte_do_detach();
	if (err)
		goto out;

	if (new_pid == 0) {
		damon_contpte_attached_pid = 0;
		goto out;
	}

	err = damon_contpte_do_attach(new_pid);
	if (!err)
		damon_contpte_attached_pid = new_pid;
out:
	mutex_unlock(&damon_contpte_lock);
	return err;
}

static int damon_contpte_pid_get(char *buf, const struct kernel_param *kp)
{
	int pid;

	mutex_lock(&damon_contpte_lock);
	pid = damon_contpte_attached_pid;
	mutex_unlock(&damon_contpte_lock);
	return sysfs_emit(buf, "%d\n", pid);
}

static const struct kernel_param_ops damon_contpte_pid_ops = {
	.set = damon_contpte_pid_set,
	.get = damon_contpte_pid_get,
};
module_param_cb(pid, &damon_contpte_pid_ops, NULL, 0644);
MODULE_PARM_DESC(pid,
	"PID to monitor; write 0 to detach.  Reading returns the attached PID.");

static int __init damon_contpte_init(void)
{
	struct damon_ctx *ctx;
	int err;

	ctx = damon_new_ctx();
	if (!ctx)
		return -ENOMEM;

	err = damon_select_ops(ctx, DAMON_OPS_VADDR);
	if (err) {
		damon_destroy_ctx(ctx);
		return err;
	}

	ctx->callback.after_aggregation = damon_contpte_after_aggregation;

	damon_contpte_ctx = ctx;
	pr_info("loaded; write a PID to /sys/module/damon_contpte/parameters/pid to start\n");
	return 0;
}

static void __exit damon_contpte_exit(void)
{
	mutex_lock(&damon_contpte_lock);
	damon_contpte_do_detach();
	mutex_unlock(&damon_contpte_lock);

	damon_destroy_ctx(damon_contpte_ctx);
	damon_contpte_ctx = NULL;
}

module_init(damon_contpte_init);
module_exit(damon_contpte_exit);

MODULE_LICENSE("GPL v2");
MODULE_DESCRIPTION("DAMON-driven ARM64 contiguous PTE folding");

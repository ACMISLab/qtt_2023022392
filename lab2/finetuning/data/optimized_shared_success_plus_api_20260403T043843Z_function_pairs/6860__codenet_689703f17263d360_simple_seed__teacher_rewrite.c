/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6860
 * Dataset record id: teacher::codenet_689703f17263d360_simple_seed::grounded_direct_v1
 * sample_id: codenet_689703f17263d360_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int find_nearest_index_f64(const double *restrict a, int n, double ave) {
    int res = 0;
    double mi = 1.0 / 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = ave - a[i];
        if (diff < 0.0) diff = -diff;
        if (diff < mi) {
            mi = diff;
            res = i;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_nearest_index_f64(const double *restrict a, int n, double ave)
{
    if (n <= 0) {
        return 0;
    }

    const double inf = 1.0 / 0.0;
    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vbest = __riscv_vfmv_v_f_f64m1(inf, vlmax);
    vuint64m1_t ibest = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(va, ave, vl);
        vfloat64m1_t vabs = __riscv_vfsgnjx_vv_f64m1(vdiff, vdiff, vl);

        vuint64m1_t idx = __riscv_vid_v_u64m1(vl);
        idx = __riscv_vadd_vx_u64m1(idx, (uint64_t)(unsigned)i, vl);

        vbool64_t m_lt = __riscv_vmflt_vv_f64m1_b64(vabs, vbest, vl);
        vbest = __riscv_vmerge_vvm_f64m1(vbest, vabs, m_lt, vl);
        ibest = __riscv_vmerge_vvm_u64m1(ibest, idx, m_lt, vl);

        i += (int)vl;
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(inf, vlmax);
    vfloat64m1_t vmin = __riscv_vfredmin_vs_f64m1_f64m1(vbest, vinit, vlmax);
    double minv = __riscv_vfmv_f_s_f64m1_f64(vmin);

    vbool64_t m_eq = __riscv_vmfeq_vf_f64m1_b64(vbest, minv, vlmax);
    vuint64m1_t vsent = __riscv_vmv_v_x_u64m1(~0ull, vlmax);
    vuint64m1_t idx_sel = __riscv_vmerge_vvm_u64m1(vsent, ibest, m_eq, vlmax);
    vuint64m1_t vminidx = __riscv_vredminu_vs_u64m1_u64m1(idx_sel, vsent, vlmax);

    return (int)__riscv_vmv_x_s_u64m1_u64(vminidx);
}

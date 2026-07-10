/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0746
 * Dataset record id: teacher::codenet_0d843da4c1726a96_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d843da4c1726a96_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double simple_seed_fp_retry(const double *v, int n, int x, double m, double ans0) {
    if (!v || n <= 0) return ans0;
    int ix = x;
    if (ix < 1) ix = 1;
    if (ix > n) ix = n;
    double ans = (m > ans0) ? m : ans0;
    int tail_start = n - ix;
    double s = v[tail_start];
    int a = 0;
    int b = 0;
    for (int i = 0; i < n; ++i) {
        double vi = v[i];
        int match = (vi == s);
        a += match;
        b += match & (i >= tail_start);
    }
    return ans + (double)a * 0.125 + (double)b * 0.25 + s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_retry(const double *v, int n, int x, double m, double ans0)
{
    if (!v || n <= 0) return ans0;

    int ix = x;
    if (ix < 1) ix = 1;
    if (ix > n) ix = n;

    double ans = (m > ans0) ? m : ans0;

    int tail_start = n - ix;
    double s = v[tail_start];

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vuint64m1_t vacc_a = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vacc_b = __riscv_vmv_v_x_u64m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vv = __riscv_vle64_v_f64m1(v + i, vl);
        vbool64_t mm = __riscv_vmfeq_vf_f64m1_b64(vv, s, vl);

        vuint64m1_t vmatch = __riscv_vmerge_vxm_u64m1(__riscv_vmv_v_x_u64m1(0, vl), 1, mm, vl);
        vacc_a = __riscv_vadd_vv_u64m1(vacc_a, vmatch, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vid = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);
        vbool64_t mtail = __riscv_vmsgeu_vx_u64m1_b64(vid, (uint64_t)tail_start, vl);
        vbool64_t mb = __riscv_vmand_mm_b64(mm, mtail, vl);
        vuint64m1_t vmatch_b = __riscv_vmerge_vxm_u64m1(__riscv_vmv_v_x_u64m1(0, vl), 1, mb, vl);
        vacc_b = __riscv_vadd_vv_u64m1(vacc_b, vmatch_b, vl);

        i += (int)vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t vsa = __riscv_vredsum_vs_u64m1_u64m1(vacc_a, vzero, vlmax);
    vuint64m1_t vsb = __riscv_vredsum_vs_u64m1_u64m1(vacc_b, vzero, vlmax);
    int a = (int)__riscv_vmv_x_s_u64m1_u64(vsa);
    int b = (int)__riscv_vmv_x_s_u64m1_u64(vsb);

    return ans + (double)a * 0.125 + (double)b * 0.25 + s;
}

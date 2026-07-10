/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2814
 * Dataset record id: teacher::codenet_67853b8d64a1b719_simple_seed::grounded_direct_v1
 * sample_id: codenet_67853b8d64a1b719_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int mot(int *a, int n, int x){
    int i = 0;
    int count = 0;
    while(i < n){
        double v = (double)(i + 1) * (100 + x) / 100.0;
        int hit = (v >= a[i] && v < a[i] + 1);
        a[i] = hit ? (i + 1) : 0;
        count += hit;
        i++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mot(int *a, int n, int x)
{
    if (n <= 0) return 0;

    const double factor = (100.0 + (double)x) * 0.01;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex_u = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)(i + 1), vl);
        vint32m1_t vindex = __riscv_vreinterpret_v_u32m1_i32m1(vindex_u);

        vint64m2_t vindex64 = __riscv_vwcvt_x_x_v_i64m2(vindex, vl);
        vfloat64m2_t vf_index = __riscv_vfcvt_f_x_v_f64m2(vindex64, vl);
        vfloat64m2_t vf_v = __riscv_vfmul_vf_f64m2(vf_index, factor, vl);
        vint64m2_t va64 = __riscv_vwcvt_x_x_v_i64m2(va, vl);
        vfloat64m2_t vf_a = __riscv_vfcvt_f_x_v_f64m2(va64, vl);

        vbool32_t m_ge = __riscv_vmfge_vv_f64m2_b32(vf_v, vf_a, vl);
        vfloat64m2_t vf_a1 = __riscv_vfadd_vf_f64m2(vf_a, 1.0, vl);
        vbool32_t m_lt = __riscv_vmflt_vv_f64m2_b32(vf_v, vf_a1, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_lt, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vy = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vy, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vindex, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(a + i), vout, vl);

        i += (int)vl;
    }

    vint32m1_t vzero_init = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_init, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

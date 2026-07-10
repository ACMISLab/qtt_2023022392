/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4364
 * Dataset record id: teacher::codenet_a7dfd2f9642c6b60_simple_seed::grounded_direct_v1
 * sample_id: codenet_a7dfd2f9642c6b60_simple_seed
 * split: train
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
void codenet_simple_seed_fp_v1(const float *restrict x,
                               const float *restrict y,
                               long long n,
                               float *restrict out_a,
                               float *restrict out_b,
                               long long *restrict ans)
{
    if (!x || !y || !out_a || !out_b || !ans || n <= 0) return;

    for (long long i = 0; i < n; ++i) {
        long long s = 1;
        long long t = 1;

        float a = x[i];
        float b = y[i] + (float)s;

        int a_lt_b = (a < b);
        s = a_lt_b ? t : s;
        b = y[i] + (float)s;

        int a_gt_b = (a > b);
        t = (a_gt_b && (s == t)) ? (t * 10) : t;

        ans[i] = a_gt_b ? 0LL : (i + 1);

        float tmp = a;
        a = b;
        b = tmp;

        out_a[i] = a;
        out_b[i] = b;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const float *restrict x, const float *restrict y, long long n, float *restrict out_a, float *restrict out_b, long long *restrict ans)
{
    if (!x || !y || !out_a || !out_b || !ans || n <= 0) return;

    for (long long i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

        vfloat32m1_t vout_a = __riscv_vfadd_vf_f32m1(vy, 1.0f, vl);

        __riscv_vse32_v_f32m1(out_a + i, vout_a, vl);
        __riscv_vse32_v_f32m1(out_b + i, vx, vl);

        vbool32_t m_gt = __riscv_vmfgt_vv_f32m1_b32(vx, vout_a, vl);
        vuint64m2_t vj = __riscv_vid_v_u64m2(vl);
        vuint64m2_t vidx1 = __riscv_vadd_vx_u64m2(vj, (uint64_t)(i + 1), vl);
        vuint64m2_t vans = __riscv_vmerge_vxm_u64m2(vidx1, 0ULL, m_gt, vl);
        __riscv_vse64_v_u64m2((uint64_t *)(ans + i), vans, vl);

        i += (long long)vl;
    }
}

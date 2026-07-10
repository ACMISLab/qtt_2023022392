/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1214
 * Dataset record id: teacher::codenet_2b21096f99a3a02d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b21096f99a3a02d_simple_seed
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
int find_min_equal_pair_sum(const int *A, const int *B, int n, int os1, int inf) {
    int os2 = 0;
    int smin = inf;
    for (int i = 0; i < n; ++i) {
        os2 += B[i];
    }
    for (int i = 0; i < n; ++i) {
        int s1 = os1 + B[i] - A[i];
        int s2 = os2 + A[i] - B[i];
        int sum = A[i] + B[i];
        if (s1 == s2 && sum < smin) {
            smin = sum;
        }
    }
    if (smin == inf) {
        smin = -1;
    }
    return smin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_equal_pair_sum(const int *A, const int *B, int n, int os1, int inf)
{
    if (n <= 0) {
        return -1;
    }

    int os2 = 0;
    for (int i = 0; i < n; ++i) {
        os2 += B[i];
    }

    int delta = os2 - os1;
    if ((delta & 1) != 0) {
        return -1;
    }
    int target_diff = delta / 2;

    const int32_t *a32 = (const int32_t *)A;
    const int32_t *b32 = (const int32_t *)B;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(inf, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(m_active, a32 + i, vlmax);
        vint32m1_t vb = __riscv_vle32_v_i32m1_m(m_active, b32 + i, vlmax);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(va, vb, vlmax);
        vint32m1_t vneg_a = __riscv_vmul_vx_i32m1(va, (int32_t)-1, vlmax);
        vint32m1_t vdiff = __riscv_vadd_vv_i32m1(vb, vneg_a, vlmax);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vdiff, target_diff, vlmax);
        vbool32_t m = __riscv_vmand_mm_b32(m_active, m_eq, vlmax);

        vmin = __riscv_vmin_vv_i32m1_m(m, vmin, vsum, vlmax);
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1(inf, vlmax), vlmax);
    int smin = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return (smin == inf) ? -1 : smin;
}

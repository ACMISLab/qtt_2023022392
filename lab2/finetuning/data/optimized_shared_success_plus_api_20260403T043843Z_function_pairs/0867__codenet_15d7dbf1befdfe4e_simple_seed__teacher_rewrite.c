/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0867
 * Dataset record id: teacher::codenet_15d7dbf1befdfe4e_simple_seed::grounded_direct_v1
 * sample_id: codenet_15d7dbf1befdfe4e_simple_seed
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
void solve_simple(const int *a, const int *b, int n, long long *A, long long *B){
    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        int bi = b[i];
        if (ai == bi) {
            *A += ai;
            *B += ai;
        } else {
            int s = ai + bi;
            if (ai > bi) {
                *A += s;
            } else {
                *B += s;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve_simple(const int *a, const int *b, int n, long long *A, long long *B)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (n <= 0) return;

    int64_t baseA = (int64_t)(*A);
    int64_t baseB = (int64_t)(*B);

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint64m2_t accA = __riscv_vmv_v_x_i64m2(0, vl);
    vint64m2_t accB = __riscv_vmv_v_x_i64m2(0, vl);

    for (int i = 0; i < n; i += (int)vl) {
        size_t remaining = (size_t)(n - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(a + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(b + i), vl);
        va = __riscv_vmerge_vvm_i32m1(vzero32, va, m, vl);
        vb = __riscv_vmerge_vvm_i32m1(vzero32, vb, m, vl);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);

        vbool32_t m_ne = __riscv_vmsne_vv_i32m1_b32(va, vb, vl);
        vint32m1_t v_eq_ai = __riscv_vmerge_vxm_i32m1(va, 0, m_ne, vl);

        vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(va, vb, vl);
        vint32m1_t v_gt_s = __riscv_vmerge_vxm_i32m1(vs, 0, m_le, vl);

        vbool32_t m_ge = __riscv_vmsle_vv_i32m1_b32(vb, va, vl);
        vint32m1_t v_lt_s = __riscv_vmerge_vxm_i32m1(vs, 0, m_ge, vl);

        vint32m1_t vA = __riscv_vadd_vv_i32m1(v_eq_ai, v_gt_s, vl);
        vint32m1_t vB = __riscv_vadd_vv_i32m1(v_eq_ai, v_lt_s, vl);

        vint64m2_t vA64 = __riscv_vwadd_vx_i64m2(vA, 0, vl);
        vint64m2_t vB64 = __riscv_vwadd_vx_i64m2(vB, 0, vl);
        accA = __riscv_vadd_vv_i64m2(accA, vA64, vl);
        accB = __riscv_vadd_vv_i64m2(accB, vB64, vl);
    }

    vint64m1_t z64 = __riscv_vmv_v_x_i64m1((int64_t)0, (size_t)1);
    vint64m1_t sumA_v = __riscv_vredsum_vs_i64m2_i64m1(accA, z64, vl);
    vint64m1_t sumB_v = __riscv_vredsum_vs_i64m2_i64m1(accB, z64, vl);

    int64_t sumA = 0;
    int64_t sumB = 0;
    __riscv_vse64_v_i64m1(&sumA, sumA_v, (size_t)1);
    __riscv_vse64_v_i64m1(&sumB, sumB_v, (size_t)1);

    *A = (long long)(baseA + sumA);
    *B = (long long)(baseB + sumB);
}

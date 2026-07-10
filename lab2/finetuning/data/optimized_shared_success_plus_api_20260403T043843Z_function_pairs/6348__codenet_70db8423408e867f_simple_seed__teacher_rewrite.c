/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6348
 * Dataset record id: teacher::codenet_70db8423408e867f_simple_seed::skeleton_first_v1
 * sample_id: codenet_70db8423408e867f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void remove_run_on_change_row(int *restrict a, int *restrict rm, int n, int *restrict update, long long *restrict res) {
    int ct = 1;
    for (int j = 1; j < n; ++j) {
        if (a[j] == a[j - 1]) {
            ++ct;
        } else {
            if (ct > 2) {
                for (int k = j - ct; k < j; ++k) {
                    int v = a[k];
                    rm[k] = 1;
                    *update |= (v > 0);
                    *res += v;
                    a[k] = 0;
                }
            }
            ct = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void remove_run_on_change_row(int *restrict a, int *restrict rm, int n, int *restrict update, long long *restrict res)
{
    int ct = 1;
    int upd = *update;
    long long acc = *res;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vbool32_t mall = __riscv_vmseq_vx_i32m1_b32(vzero32, 0, vlmax);

    for (int j = 1; j < n; ++j) {
        if (a[j] == a[j - 1]) {
            ++ct;
        } else {
            if (ct > 2) {
                int k = j - ct;
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
                vbool32_t anypos = __riscv_vmsne_vx_i32m1_b32(vzero32, 0, vlmax);

                while (k < j) {
                    size_t rem = (size_t)(j - k);
                    size_t chunk = rem < vlmax ? rem : vlmax;
                    vbool32_t m = (chunk == vlmax) ? mall : __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(a + k), vlmax);
                    vint64m2_t vw = __riscv_vsext_vf2_i64m2(v, vlmax);
                    vsum = __riscv_vadd_vv_i64m2(vsum, vw, vlmax);

                    vbool32_t vpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
                    vpos = __riscv_vmand_mm_b32(m, vpos, vlmax);
                    anypos = __riscv_vmor_mm_b32(anypos, vpos, vlmax);

                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                    __riscv_vse32_v_i32m1_m(m, (int32_t *)(rm + k), vone, vlmax);
                    __riscv_vse32_v_i32m1_m(m, (int32_t *)(a + k), vzero32, vlmax);

                    k += (int)chunk;
                }

                vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
                acc += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
                upd |= (__riscv_vcpop_m_b32(anypos, vlmax) != 0);
            }
            ct = 1;
        }
    }

    *update = upd;
    *res = acc;
}

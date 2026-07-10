/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4840
 * Dataset record id: teacher::codenet_bd7ead1b58bab225_simple_seed::grounded_direct_v1
 * sample_id: codenet_bd7ead1b58bab225_simple_seed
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
int update_sequence_and_clear(int *restrict row, int x, int seq, int *restrict score, int match) {
    if (match) {
        seq++;
    } else {
        if (seq >= 3) {
            for (int i = 1; i <= seq; ++i) {
                *score += row[x - i];
                row[x - i] = 0;
            }
        }
        seq = 1;
    }
    return seq;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_sequence_and_clear(int *restrict row, int x, int seq, int *restrict score, int match)
{
    if (match) {
        seq++;
    } else {
        if (seq >= 3) {
            int remaining = seq;
            int32_t *base = (int32_t *)row + (x - remaining);

            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            int offset = 0;
            for (; offset + (int)vl <= remaining; offset += (int)vl) {
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + offset), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                __riscv_vse32_v_i32m1((int32_t *)(base + offset), vzero, vl);
            }

            int32_t tail_sum = 0;
            for (; offset < remaining; ++offset) {
                tail_sum += base[offset];
                base[offset] = 0;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int32_t red_buf[1];
            size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
            __riscv_vse32_v_i32m1((int32_t *)red_buf, vred, vl1);

            *score += (int)(red_buf[0] + tail_sum);
        }
        seq = 1;
    }
    return seq;
}

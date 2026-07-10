/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1703
 * Dataset record id: teacher::codenet_3c7c51bb379889ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_3c7c51bb379889ba_simple_seed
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
void mark_horizontal_runs(const int *restrict row, int w, unsigned char *restrict mark) {
    int j = 0;
    while (j < w) {
        int l = 0;
        int v = row[j];
        if (v != 0) {
            while (j + l < w && row[j + l] == v) {
                ++l;
            }
            if (l >= 3) {
                int k = j;
                while (k < j + l) {
                    mark[k] = 1;
                    ++k;
                }
            }
        }
        ++j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_horizontal_runs(const int *restrict row, int w, unsigned char *restrict mark)
{
    int j = 0;
    while (j < w) {
        int v = row[j];
        if (v == 0) {
            ++j;
            continue;
        }

        int start = j;
        int pos = j;
        while (pos < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - pos));
            vint32m1_t x = __riscv_vle32_v_i32m1((const int32_t *)(row + pos), vl);
            vbool32_t mismatch = __riscv_vmsne_vx_i32m1_b32(x, v, vl);
            long first = __riscv_vfirst_m_b32(mismatch, vl);
            if (first >= 0) {
                pos += (int)first;
                break;
            }
            pos += (int)vl;
        }

        int run_end = pos;
        if (run_end - start >= 3) {
            for (int k = start; k < run_end;) {
                size_t vl8 = __riscv_vsetvl_e8m1((size_t)(run_end - k));
                vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl8);
                __riscv_vse8_v_u8m1((uint8_t *)(mark + k), ones, vl8);
                k += (int)vl8;
            }
        }

        j = run_end;
    }
}

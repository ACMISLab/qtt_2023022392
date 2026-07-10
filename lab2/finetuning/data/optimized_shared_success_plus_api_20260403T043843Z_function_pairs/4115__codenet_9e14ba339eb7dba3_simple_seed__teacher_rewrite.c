/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4115
 * Dataset record id: teacher::codenet_9e14ba339eb7dba3_simple_seed::grounded_direct_v1
 * sample_id: codenet_9e14ba339eb7dba3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void shift_column_prefix_after_zero_runs(int rows, int cols, int j, int *restrict st) {
    int cnt = 0;
    for (int i = 0; i + cnt < rows; ++i) {
        if (st[i * cols + j] == 0) {
            cnt++;
        } else {
            if (cnt > 0) {
                for (int r = i; r >= 0; --r) {
                    st[(r + cnt) * cols + j] = st[r * cols + j];
                    st[r * cols + j] = 0;
                }
                i = i + cnt;
                cnt = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shift_column_prefix_after_zero_runs(int rows, int cols, int j, int *restrict st)
{
    int cnt = 0;

    if (cols != 1) {
        for (int i = 0; i + cnt < rows; ++i) {
            if (st[i * cols + j] == 0) {
                cnt++;
            } else {
                if (cnt > 0) {
                    for (int r = i; r >= 0; --r) {
                        st[(r + cnt) * cols + j] = st[r * cols + j];
                        st[r * cols + j] = 0;
                    }
                    i = i + cnt;
                    cnt = 0;
                }
            }
        }
        return;
    }

    int32_t *base = (int32_t *)st + j;

    for (int i = 0; i + cnt < rows; ++i) {
        if (base[i] == 0) {
            cnt++;
            continue;
        }

        if (cnt > 0) {
            int idx = i + 1;
            while (idx > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)idx);
                int start = idx - (int)vl;
                vint32m1_t v = __riscv_vle32_v_i32m1(base + start, vl);
                __riscv_vse32_v_i32m1(base + start + cnt, v, vl);
                idx = start;
            }

            int off = 0;
            while (off < cnt) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - off));
                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(base + off, z, vl);
                off += (int)vl;
            }

            i = i + cnt;
            cnt = 0;
        }
    }
}

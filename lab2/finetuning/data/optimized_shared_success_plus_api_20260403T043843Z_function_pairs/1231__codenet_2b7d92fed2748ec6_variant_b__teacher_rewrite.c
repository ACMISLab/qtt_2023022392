/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1231
 * Dataset record id: teacher::codenet_2b7d92fed2748ec6_variant_b::grounded_direct_v1
 * sample_id: codenet_2b7d92fed2748ec6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int accumulate_matrix_wavefront(const int *matrix, int rows, int cols, int *accum, unsigned char *state) {
    if (!matrix || !accum || !state || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        accum[i] = 0;
        state[i] = 0;
        i++;
    }

    int pivot = 0;
    int processed = 0;
    do {
        int pr = pivot / cols;
        int pc = pivot % cols;
        int value = matrix[pivot];
        int magnitude = value < 0 ? -value : value;
        int span = rows < cols ? rows : cols;
        if (span < 2) {
            span = 2;
        }
        int step = (magnitude % (span - 1)) + 1;

        int k = 2;
        while (pc + k * step < cols) {
            int idx = pr * cols + (pc + k * step);
            accum[idx] += value;
            state[idx] = 1;
            k++;
        }

        k = 2;
        while (pr + k * step < rows) {
            int idx = (pr + k * step) * cols + pc;
            accum[idx] += value;
            state[idx] = 1;
            k++;
        }

        int rr = pr - 1;
        int local_sum = 0;
        while (rr <= pr + 1) {
            if (rr >= 0 && rr < rows) {
                int cc = pc - 1;
                while (cc <= pc + 1) {
                    if (cc >= 0 && cc < cols) {
                        local_sum += matrix[rr * cols + cc];
                    }
                    cc++;
                }
            }
            rr++;
        }

        accum[pivot] += local_sum;
        state[pivot] = 2;
        processed++;

        pivot++;
        while (pivot < total && state[pivot] != 0) {
            pivot++;
        }
    } while (pivot < total);

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_matrix_wavefront(const int *matrix, int rows, int cols, int *accum, unsigned char *state)
{
    if (!matrix || !accum || !state || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + i, vzero, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(state + i), vzero, vl);
        i += (int)vl;
    }

    int pivot = 0;
    int processed = 0;
    do {
        int pr = pivot / cols;
        int pc = pivot % cols;
        int value = matrix[pivot];
        int magnitude = value < 0 ? -value : value;
        int span = rows < cols ? rows : cols;
        if (span < 2) {
            span = 2;
        }
        int step = (magnitude % (span - 1)) + 1;

        int maxk_col = (cols - 1 - pc) / step;
        int h_count = (maxk_col >= 2) ? (maxk_col - 1) : 0;
        if (h_count > 0) {
            int base_idx = pr * cols + (pc + 2 * step);
            ptrdiff_t byte_stride_acc = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            ptrdiff_t byte_stride_state = (ptrdiff_t)step;

            int done = 0;
            while (done < h_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(h_count - done));

                int *acc_base = accum + base_idx + done * step;
                vint32m1_t vacc = __riscv_vlse32_v_i32m1(acc_base, byte_stride_acc, vl);
                vacc = __riscv_vadd_vx_i32m1(vacc, value, vl);
                __riscv_vsse32_v_i32m1(acc_base, byte_stride_acc, vacc, vl);

                vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(state + base_idx + done * step), byte_stride_state, vone, vl);

                done += (int)vl;
            }
        }

        int maxk_row = (rows - 1 - pr) / step;
        int v_count = (maxk_row >= 2) ? (maxk_row - 1) : 0;
        if (v_count > 0) {
            int idx_stride = step * cols;
            int base_idx = (pr + 2 * step) * cols + pc;
            ptrdiff_t byte_stride_acc = (ptrdiff_t)idx_stride * (ptrdiff_t)sizeof(int);
            ptrdiff_t byte_stride_state = (ptrdiff_t)idx_stride;

            int done = 0;
            while (done < v_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(v_count - done));

                int *acc_base = accum + base_idx + done * idx_stride;
                vint32m1_t vacc = __riscv_vlse32_v_i32m1(acc_base, byte_stride_acc, vl);
                vacc = __riscv_vadd_vx_i32m1(vacc, value, vl);
                __riscv_vsse32_v_i32m1(acc_base, byte_stride_acc, vacc, vl);

                vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(state + base_idx + done * idx_stride), byte_stride_state, vone, vl);

                done += (int)vl;
            }
        }

        int rr = pr - 1;
        int local_sum = 0;
        while (rr <= pr + 1) {
            if (rr >= 0 && rr < rows) {
                int cc = pc - 1;
                while (cc <= pc + 1) {
                    if (cc >= 0 && cc < cols) {
                        local_sum += matrix[rr * cols + cc];
                    }
                    cc++;
                }
            }
            rr++;
        }

        accum[pivot] += local_sum;
        state[pivot] = 2;
        processed++;

        pivot++;
        while (pivot < total && state[pivot] != 0) {
            pivot++;
        }
    } while (pivot < total);

    return processed;
}

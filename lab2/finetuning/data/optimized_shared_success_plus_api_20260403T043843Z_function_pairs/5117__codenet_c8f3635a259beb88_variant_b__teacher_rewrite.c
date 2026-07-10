/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5117
 * Dataset record id: teacher::codenet_c8f3635a259beb88_variant_b::grounded_direct_v1
 * sample_id: codenet_c8f3635a259beb88_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int build_neighborhood_prefix_table(const int *matrix, int rows, int cols, int *kmp_next, int *row_score) {
    if (matrix == 0 || kmp_next == 0 || row_score == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int top = (r > 0) ? (r - 1) : r;
        int bottom = (r + 1 < rows) ? (r + 1) : r;
        int next_base = r * (cols + 1);

        kmp_next[next_base] = -1;
        int prefix_end = -1;
        int suffix_end = 0;

        while (suffix_end < cols) {
            int cur_signal = matrix[top * cols + suffix_end]
                           + 2 * matrix[r * cols + suffix_end]
                           + matrix[bottom * cols + suffix_end];

            while (prefix_end >= 0) {
                int p = prefix_end;
                int pre_signal = matrix[top * cols + p]
                               + 2 * matrix[r * cols + p]
                               + matrix[bottom * cols + p];
                if (cur_signal == pre_signal) {
                    break;
                }
                prefix_end = kmp_next[next_base + prefix_end];
            }

            prefix_end = prefix_end + 1;
            kmp_next[next_base + suffix_end + 1] = prefix_end;
            suffix_end = suffix_end + 1;
        }

        int c = 1;
        int energy = 0;
        while (c <= cols) {
            energy += kmp_next[next_base + c];
            c = c + 1;
        }
        row_score[r] = energy;
        r = r + 1;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_prefix_table(const int *matrix, int rows, int cols, int *kmp_next, int *row_score)
{
    if (matrix == 0 || kmp_next == 0 || row_score == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    int signal_buf[cols];
    int r = 0;
    while (r < rows) {
        int top = (r > 0) ? (r - 1) : r;
        int bottom = (r + 1 < rows) ? (r + 1) : r;
        int next_base = r * (cols + 1);

        int c_vec = 0;
        while (c_vec < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c_vec));
            vint32m1_t vtop = __riscv_vle32_v_i32m1(matrix + top * cols + c_vec, vl);
            vint32m1_t vmid = __riscv_vle32_v_i32m1(matrix + r * cols + c_vec, vl);
            vint32m1_t vbot = __riscv_vle32_v_i32m1(matrix + bottom * cols + c_vec, vl);
            vint32m1_t vmid2 = __riscv_vadd_vv_i32m1(vmid, vmid, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vmid2, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot, vl);
            __riscv_vse32_v_i32m1(signal_buf + c_vec, vsum, vl);
            c_vec += (int)vl;
        }

        kmp_next[next_base] = -1;
        int prefix_end = -1;
        int suffix_end = 0;

        while (suffix_end < cols) {
            int cur_signal = signal_buf[suffix_end];

            while (prefix_end >= 0) {
                int pre_signal = signal_buf[prefix_end];
                if (cur_signal == pre_signal) {
                    break;
                }
                prefix_end = kmp_next[next_base + prefix_end];
            }

            prefix_end = prefix_end + 1;
            kmp_next[next_base + suffix_end + 1] = prefix_end;
            suffix_end = suffix_end + 1;
        }

        int c = 1;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (c <= cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c + 1));
            vint32m1_t vnext = __riscv_vle32_v_i32m1(kmp_next + next_base + c, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vnext, vl);
            c += (int)vl;
        }

        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        row_score[r] = __riscv_vmv_x_s_i32m1_i32(vred);
        r = r + 1;
    }

    return 0;
}

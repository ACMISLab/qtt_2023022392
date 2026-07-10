/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6615
 * Dataset record id: teacher::codenet_02793b0052308bea_variant_b::grounded_direct_v1
 * sample_id: codenet_02793b0052308bea_variant_b
 * split: val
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
int block_filter_and_neighbor_sum(int rows, int cols, const int in[rows][cols], int out[rows][cols], const int blacklist[], int blacklist_len) {
    int muted = 0;

    for (int bi = 0; bi < rows; bi += 2) {
        for (int bj = 0; bj < cols; bj += 2) {
            int i_end = bi + 2;
            int j_end = bj + 2;
            if (i_end > rows) i_end = rows;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int value = in[i][j];
                    int blocked = 0;

                    for (int k = 0; k < blacklist_len; ++k) {
                        if (value == blacklist[k]) {
                            blocked = 1;
                            muted++;
                            break;
                        }
                    }

                    if (blocked) {
                        out[i][j] = 0;
                    } else {
                        int sum = 0;
                        for (int ni = i - 1; ni <= i + 1; ++ni) {
                            for (int nj = j - 1; nj <= j + 1; ++nj) {
                                if (ni >= 0 && ni < rows && nj >= 0 && nj < cols) {
                                    sum += in[ni][nj];
                                }
                            }
                        }
                        out[i][j] = sum;
                    }
                }
            }
        }
    }

    return muted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_filter_and_neighbor_sum(int rows, int cols, const int in[rows][cols], int out[rows][cols], const int blacklist[], int blacklist_len)
{
    int muted = 0;
    size_t vl3 = __riscv_vsetvl_e32m1(3);
    vint32m1_t vzero3 = __riscv_vmv_v_x_i32m1(0, vl3);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int value = in[i][j];
            int blocked = 0;

            for (int k = 0; k < blacklist_len; ++k) {
                if (value == blacklist[k]) {
                    blocked = 1;
                    ++muted;
                    break;
                }
            }

            if (blocked) {
                out[i][j] = 0;
                continue;
            }

            int sum = 0;
            if (i > 0 && (i + 1) < rows && j > 0 && (j + 1) < cols && vl3 == 3) {
                const int *top_ptr = &in[i - 1][j - 1];
                const int *mid_ptr = &in[i][j - 1];
                const int *bot_ptr = &in[i + 1][j - 1];

                vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr, vl3);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(mid_ptr, vl3);
                vint32m1_t vbot = __riscv_vle32_v_i32m1(bot_ptr, vl3);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vmid, vl3);
                vsum = __riscv_vadd_vv_i32m1(vsum, vbot, vl3);

                vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero3, vl3);
                sum = __riscv_vmv_x_s_i32m1_i32(vres);
            } else {
                for (int ni = i - 1; ni <= i + 1; ++ni) {
                    for (int nj = j - 1; nj <= j + 1; ++nj) {
                        if (ni >= 0 && ni < rows && nj >= 0 && nj < cols) {
                            sum += in[ni][nj];
                        }
                    }
                }
            }

            out[i][j] = sum;
        }
    }

    return muted;
}

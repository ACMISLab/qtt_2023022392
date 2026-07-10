/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3866
 * Dataset record id: teacher::codenet_93e2e2879c3eb203_variant_b::grounded_direct_v1
 * sample_id: codenet_93e2e2879c3eb203_variant_b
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
int collect_monotonic_tile_scores(const int *matrix, int rows, int cols, int stride, int tile_h, int tile_w, int *scores) {
    if (!matrix || !scores || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int score_count = 0;

    for (int base_r = 0; base_r + tile_h <= rows; base_r += tile_h) {
        for (int base_c = 0; base_c + tile_w <= cols; base_c += tile_w) {
            int monotonic = 1;
            int core_sum = 0;

            for (int r = 0; r < tile_h && monotonic; ++r) {
                const int *row_ptr = matrix + (base_r + r) * stride + base_c;
                for (int c = 0; c < tile_w; ++c) {
                    int v = row_ptr[c];
                    core_sum += v;
                    if (c > 0 && row_ptr[c - 1] > v) {
                        monotonic = 0;
                        break;
                    }
                }
            }

            if (!monotonic) {
                continue;
            }

            int neighbor_sum = 0;

            for (int r = base_r; r < base_r + tile_h; ++r) {
                if (base_c > 0) {
                    neighbor_sum += matrix[r * stride + (base_c - 1)];
                }
                if (base_c + tile_w < cols) {
                    neighbor_sum += matrix[r * stride + (base_c + tile_w)];
                }
            }

            for (int c = base_c; c < base_c + tile_w; ++c) {
                if (base_r > 0) {
                    neighbor_sum += matrix[(base_r - 1) * stride + c];
                }
                if (base_r + tile_h < rows) {
                    neighbor_sum += matrix[(base_r + tile_h) * stride + c];
                }
            }

            scores[score_count++] = core_sum + neighbor_sum;
        }
    }

    return score_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_monotonic_tile_scores(const int *matrix, int rows, int cols, int stride, int tile_h, int tile_w, int *scores)
{
    if (!matrix || !scores || rows <= 0 || cols <= 0 || stride < cols || tile_h <= 0 || tile_w <= 0) {
        return 0;
    }

    int score_count = 0;
    long byte_stride = (long)stride * (long)sizeof(int);
    unsigned long vlmax = __riscv_vsetvlmax_e32m1();

    for (int base_r = 0; base_r + tile_h <= rows; base_r += tile_h) {
        for (int base_c = 0; base_c + tile_w <= cols; base_c += tile_w) {
            int monotonic = 1;
            vint32m1_t vcore = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = 0; r < tile_h && monotonic; ++r) {
                const int *row_ptr = matrix + (base_r + r) * stride + base_c;
                int c = 0;
                int prev = row_ptr[0];
                while (c < tile_w) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(tile_w - c));
                    vint32m1_t vcur = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vcore = __riscv_vadd_vv_i32m1(vcore, vcur, vl);

                    vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
                    vbool32_t vbad = __riscv_vmsgt_vv_i32m1_b32(vprev, vcur, vl);
                    if (__riscv_vcpop_m_b32(vbad, vl) != 0) {
                        monotonic = 0;
                        break;
                    }

                    prev = row_ptr[c + (int)vl - 1];
                    c += (int)vl;
                }
            }

            if (!monotonic) {
                continue;
            }

            vint32m1_t vneighbor = __riscv_vmv_v_x_i32m1(0, vlmax);

            if (base_c > 0 || base_c + tile_w < cols) {
                int r = 0;
                while (r < tile_h) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(tile_h - r));

                    if (base_c > 0 && base_c + tile_w < cols) {
                        const int *left_ptr = matrix + (base_r + r) * stride + (base_c - 1);
                        const int *right_ptr = matrix + (base_r + r) * stride + (base_c + tile_w);
                        vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_ptr, byte_stride, vl);
                        vint32m1_t vright = __riscv_vlse32_v_i32m1(right_ptr, byte_stride, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                        vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vsum, vl);
                    } else if (base_c > 0) {
                        const int *left_ptr = matrix + (base_r + r) * stride + (base_c - 1);
                        vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_ptr, byte_stride, vl);
                        vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vleft, vl);
                    } else {
                        const int *right_ptr = matrix + (base_r + r) * stride + (base_c + tile_w);
                        vint32m1_t vright = __riscv_vlse32_v_i32m1(right_ptr, byte_stride, vl);
                        vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vright, vl);
                    }
                    r += (int)vl;
                }
            }

            if (base_r > 0 || base_r + tile_h < rows) {
                int c = 0;
                while (c < tile_w) {
                    unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(tile_w - c));

                    if (base_r > 0 && base_r + tile_h < rows) {
                        const int *top_ptr = matrix + (base_r - 1) * stride + (base_c + c);
                        const int *bottom_ptr = matrix + (base_r + tile_h) * stride + (base_c + c);
                        vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr, vl);
                        vint32m1_t vbottom = __riscv_vle32_v_i32m1(bottom_ptr, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbottom, vl);
                        vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vsum, vl);
                    } else if (base_r > 0) {
                        const int *top_ptr = matrix + (base_r - 1) * stride + (base_c + c);
                        vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr, vl);
                        vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vtop, vl);
                    } else {
                        const int *bottom_ptr = matrix + (base_r + tile_h) * stride + (base_c + c);
                        vint32m1_t vbottom = __riscv_vle32_v_i32m1(bottom_ptr, vl);
                        vneighbor = __riscv_vadd_vv_i32m1(vneighbor, vbottom, vl);
                    }
                    c += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vcore_sum = __riscv_vredsum_vs_i32m1_i32m1(vcore, vzero, vlmax);
            vint32m1_t vneighbor_sum = __riscv_vredsum_vs_i32m1_i32m1(vneighbor, vzero, vlmax);
            int core_sum = __riscv_vmv_x_s_i32m1_i32(vcore_sum);
            int neighbor_sum = __riscv_vmv_x_s_i32m1_i32(vneighbor_sum);

            scores[score_count++] = core_sum + neighbor_sum;
        }
    }

    return score_count;
}

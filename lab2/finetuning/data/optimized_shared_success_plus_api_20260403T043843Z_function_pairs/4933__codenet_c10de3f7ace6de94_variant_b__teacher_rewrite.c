/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4933
 * Dataset record id: teacher::codenet_c10de3f7ace6de94_variant_b::grounded_direct_v1
 * sample_id: codenet_c10de3f7ace6de94_variant_b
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
int scan_matrix_neighborhood_hits(const int *matrix, int rows, int cols, int max_radius, int target, unsigned char *hit_map)
{
    int total_hits = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (max_radius < 1) {
        max_radius = 1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int found = 0;

            for (int radius = 1; radius <= max_radius; ++radius) {
                int sum = 0;

                for (int rr = r - radius; rr <= r + radius; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const int *row_ptr = matrix + rr * cols;
                    int c0 = c - radius;
                    int c1 = c + radius;

                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += row_ptr[cc];
                    }
                }

                if (sum == target) {
                    found = 1;
                    break;
                }
            }

            if (hit_map != 0) {
                hit_map[r * cols + c] = (unsigned char)found;
            }
            total_hits += found;
        }
    }

    return total_hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_matrix_neighborhood_hits(const int *matrix, int rows, int cols, int max_radius, int target, unsigned char *hit_map)
{
    int total_hits = 0;

    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (max_radius < 1) {
        max_radius = 1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int found = 0;

            for (int radius = 1; radius <= max_radius; ++radius) {
                int sum = 0;

                int rr0 = r - radius;
                int rr1 = r + radius;
                if (rr0 < 0) {
                    rr0 = 0;
                }
                if (rr1 >= rows) {
                    rr1 = rows - 1;
                }

                int c0 = c - radius;
                int c1 = c + radius;
                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }

                int span = c1 - c0 + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)span);

                for (int rr = rr0; rr <= rr1; ++rr) {
                    const int *p = matrix + rr * cols + c0;
                    int remaining = span;

                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
                    while (remaining >= (int)vl) {
                        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                        p += vl;
                        remaining -= (int)vl;
                    }
                    if (remaining) {
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vl);
                        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, p, vl);
                        v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    }

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                    sum += __riscv_vmv_x_s_i32m1_i32(vred);
                }

                if (sum == target) {
                    found = 1;
                    break;
                }
            }

            if (hit_map != 0) {
                hit_map[r * cols + c] = (unsigned char)found;
            }
            total_hits += found;
        }
    }

    return total_hits;
}

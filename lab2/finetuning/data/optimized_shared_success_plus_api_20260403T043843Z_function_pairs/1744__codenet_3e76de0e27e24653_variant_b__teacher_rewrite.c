/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1744
 * Dataset record id: teacher::codenet_3e76de0e27e24653_variant_b::grounded_direct_v1
 * sample_id: codenet_3e76de0e27e24653_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int neighbor_digit_prefix_accumulate(int rows, int cols, const int input[rows][cols], int base, int output[rows][cols]) {
    if (rows <= 0 || cols <= 0 || base < 2 || base > 16) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center_digits[64];
            int center_len = 0;
            long long center_value = input[r][c];
            if (center_value < 0) {
                center_value = -center_value;
            }
            do {
                center_digits[center_len++] = (int)(center_value % base);
                center_value /= base;
            } while (center_value > 0 && center_len < 64);

            int score = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }

                    int nr = r + dr;
                    int nc = c + dc;
                    if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                        continue;
                    }

                    int neighbor_digits[64];
                    int neighbor_len = 0;
                    long long neighbor_value = input[nr][nc];
                    if (neighbor_value < 0) {
                        neighbor_value = -neighbor_value;
                    }
                    do {
                        neighbor_digits[neighbor_len++] = (int)(neighbor_value % base);
                        neighbor_value /= base;
                    } while (neighbor_value > 0 && neighbor_len < 64);

                    int limit = center_len < neighbor_len ? center_len : neighbor_len;
                    for (int k = 0; k < limit; ++k) {
                        if (center_digits[k] != neighbor_digits[k]) {
                            break;
                        }
                        score += 1;
                    }
                }
            }

            output[r][c] = score;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighbor_digit_prefix_accumulate(int rows, int cols, const int input[rows][cols], int base, int output[rows][cols]) {
    if (rows <= 0 || cols <= 0 || base < 2 || base > 16) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (c > 0 && c + 1 < cols) {
                continue;
            }

            long long center0 = input[r][c];
            if (center0 < 0) {
                center0 = -center0;
            }

            int score0 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    long long neigh0 = input[nr][nc];
                    if (neigh0 < 0) {
                        neigh0 = -neigh0;
                    }

                    int cnt = 0;
                    do {
                        if ((int)(center0 % base) != (int)(neigh0 % base)) {
                            break;
                        }
                        ++cnt;
                        center0 /= base;
                        neigh0 /= base;
                    } while (center0 > 0 && neigh0 > 0 && cnt < 64);

                    score0 += cnt;
                    center0 = input[r][c];
                    if (center0 < 0) {
                        center0 = -center0;
                    }
                }
            }
            output[r][c] = score0;
        }

        if (cols <= 2) {
            continue;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vcenter_s = __riscv_vle32_v_i32m1(&input[r][c], vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vcenter_s, 31, vl);
            vint32m1_t vabs_s = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vcenter_s, vsign, vl), vsign, vl);
            vuint32m1_t vcenter = __riscv_vreinterpret_v_i32m1_u32m1(vabs_s);

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }

                    vint32m1_t vneigh_s = __riscv_vle32_v_i32m1(&input[nr][c + dc], vl);
                    vint32m1_t vsign_n = __riscv_vsra_vx_i32m1(vneigh_s, 31, vl);
                    vint32m1_t vabs_n_s = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vneigh_s, vsign_n, vl), vsign_n, vl);
                    vuint32m1_t vneigh = __riscv_vreinterpret_v_i32m1_u32m1(vabs_n_s);

                    vuint32m1_t va = vcenter;
                    vuint32m1_t vb = vneigh;
                    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

                    vuint32m1_t ra = __riscv_vremu_vx_u32m1(va, (uint32_t)base, vl);
                    vuint32m1_t rb = __riscv_vremu_vx_u32m1(vb, (uint32_t)base, vl);
                    vbool32_t active = __riscv_vmseq_vv_u32m1_b32(ra, rb, vl);
                    vcnt = __riscv_vadd_vx_i32m1_m(active, vcnt, 1, vl);

                    va = __riscv_vdivu_vx_u32m1(va, (uint32_t)base, vl);
                    vb = __riscv_vdivu_vx_u32m1(vb, (uint32_t)base, vl);

                    active = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_u32m1_b32(va, 0, vl), vl);
                    active = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_u32m1_b32(vb, 0, vl), vl);

                    for (int k = 1; k < 64; ++k) {
                        if (__riscv_vcpop_m_b32(active, vl) == 0) {
                            break;
                        }

                        ra = __riscv_vremu_vx_u32m1(va, (uint32_t)base, vl);
                        rb = __riscv_vremu_vx_u32m1(vb, (uint32_t)base, vl);
                        active = __riscv_vmand_mm_b32(active, __riscv_vmseq_vv_u32m1_b32(ra, rb, vl), vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(active, vcnt, 1, vl);

                        va = __riscv_vdivu_vx_u32m1(va, (uint32_t)base, vl);
                        vb = __riscv_vdivu_vx_u32m1(vb, (uint32_t)base, vl);
                        active = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_u32m1_b32(va, 0, vl), vl);
                        active = __riscv_vmand_mm_b32(active, __riscv_vmsne_vx_u32m1_b32(vb, 0, vl), vl);
                    }

                    vscore = __riscv_vadd_vv_i32m1(vscore, vcnt, vl);
                }
            }

            __riscv_vse32_v_i32m1(&output[r][c], vscore, vl);
            c += (int)vl;
        }
    }

    return 0;
}

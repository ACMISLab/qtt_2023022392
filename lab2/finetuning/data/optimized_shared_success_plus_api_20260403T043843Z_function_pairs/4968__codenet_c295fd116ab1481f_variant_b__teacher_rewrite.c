/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4968
 * Dataset record id: teacher::codenet_c295fd116ab1481f_variant_b::grounded_direct_v1
 * sample_id: codenet_c295fd116ab1481f_variant_b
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
int scan_latin_blocks_8x8(const int grid[8][8], int conflict[8][8]) {
    int valid_blocks = 0;

    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            conflict[r][c] = 0;
        }
    }

    for (int br = 0; br < 8; br += 4) {
        for (int bc = 0; bc < 8; bc += 4) {
            int has_conflict = 0;

            for (int lr = 0; lr < 4; ++lr) {
                for (int c1 = 0; c1 < 4; ++c1) {
                    for (int c2 = c1 + 1; c2 < 4; ++c2) {
                        int a = grid[br + lr][bc + c1];
                        int b = grid[br + lr][bc + c2];
                        if (a == b) {
                            conflict[br + lr][bc + c1] += 1;
                            conflict[br + lr][bc + c2] += 1;
                            has_conflict = 1;
                        }
                    }
                }
            }

            for (int lc = 0; lc < 4; ++lc) {
                for (int r1 = 0; r1 < 4; ++r1) {
                    for (int r2 = r1 + 1; r2 < 4; ++r2) {
                        int a = grid[br + r1][bc + lc];
                        int b = grid[br + r2][bc + lc];
                        if (a == b) {
                            conflict[br + r1][bc + lc] += 1;
                            conflict[br + r2][bc + lc] += 1;
                            has_conflict = 1;
                        }
                    }
                }
            }

            if (!has_conflict) {
                valid_blocks += 1;
            }
        }
    }

    return valid_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_latin_blocks_8x8(const int grid[8][8], int conflict[8][8])
{
    for (int r = 0; r < 8; ++r) {
        size_t remaining = 8;
        int32_t *dst = (int32_t *)&conflict[r][0];
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            __riscv_vse32_v_i32m1(dst, __riscv_vmv_v_x_i32m1(0, vl), vl);
            dst += vl;
            remaining -= vl;
        }
    }

    const uintptr_t grid_addr = (uintptr_t)&grid[0][0];
    const uintptr_t conf_addr = (uintptr_t)&conflict[0][0];
    const size_t bytes = (size_t)64 * sizeof(int);
    if ((grid_addr < conf_addr + bytes) && (conf_addr < grid_addr + bytes)) {
        int valid_blocks = 0;
        for (int br = 0; br < 8; br += 4) {
            for (int bc = 0; bc < 8; bc += 4) {
                int has_conflict = 0;

                for (int lr = 0; lr < 4; ++lr) {
                    for (int c1 = 0; c1 < 4; ++c1) {
                        for (int c2 = c1 + 1; c2 < 4; ++c2) {
                            int a = grid[br + lr][bc + c1];
                            int b = grid[br + lr][bc + c2];
                            if (a == b) {
                                conflict[br + lr][bc + c1] += 1;
                                conflict[br + lr][bc + c2] += 1;
                                has_conflict = 1;
                            }
                        }
                    }
                }

                for (int lc = 0; lc < 4; ++lc) {
                    for (int r1 = 0; r1 < 4; ++r1) {
                        for (int r2 = r1 + 1; r2 < 4; ++r2) {
                            int a = grid[br + r1][bc + lc];
                            int b = grid[br + r2][bc + lc];
                            if (a == b) {
                                conflict[br + r1][bc + lc] += 1;
                                conflict[br + r2][bc + lc] += 1;
                                has_conflict = 1;
                            }
                        }
                    }
                }

                if (!has_conflict) {
                    valid_blocks += 1;
                }
            }
        }
        return valid_blocks;
    }

    const size_t vl4 = __riscv_vsetvl_e32m1(4);
    const ptrdiff_t stride_b = (ptrdiff_t)(8 * sizeof(int32_t));

    int valid_blocks = 0;
    for (int br = 0; br < 8; br += 4) {
        for (int bc = 0; bc < 8; bc += 4) {
            int has_conflict = 0;

            for (int lr = 0; lr < 4; ++lr) {
                const int32_t *row = (const int32_t *)&grid[br + lr][bc];
                vint32m1_t v = __riscv_vle32_v_i32m1(row, vl4);

                vint32m1_t c = __riscv_vle32_v_i32m1((int32_t *)&conflict[br + lr][bc], vl4);

                int32_t fill0 = __riscv_vmv_x_s_i32m1_i32(v);
                vint32m1_t v1 = __riscv_vslide1down_vx_i32m1(v, fill0, vl4);
                int32_t fill1 = __riscv_vmv_x_s_i32m1_i32(v1);
                vint32m1_t v2 = __riscv_vslide1down_vx_i32m1(v1, fill1, vl4);
                int32_t fill2 = __riscv_vmv_x_s_i32m1_i32(v2);
                vint32m1_t v3 = __riscv_vslide1down_vx_i32m1(v2, fill2, vl4);

                vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(v, v1, vl4);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(v, v2, vl4);
                vbool32_t m3 = __riscv_vmseq_vv_i32m1_b32(v, v3, vl4);

                c = __riscv_vadd_vx_i32m1_m(m1, c, 1, vl4);
                c = __riscv_vadd_vx_i32m1_m(m2, c, 1, vl4);
                c = __riscv_vadd_vx_i32m1_m(m3, c, 1, vl4);
                __riscv_vse32_v_i32m1((int32_t *)&conflict[br + lr][bc], c, vl4);

                int a0 = row[0], a1 = row[1], a2 = row[2], a3 = row[3];
                if ((a0 == a1) || (a0 == a2) || (a0 == a3) || (a1 == a2) || (a1 == a3) || (a2 == a3)) {
                    has_conflict = 1;
                }
            }

            for (int lc = 0; lc < 4; ++lc) {
                const int32_t *col = (const int32_t *)&grid[br][bc + lc];
                vint32m1_t v = __riscv_vlse32_v_i32m1(col, stride_b, vl4);

                int32_t *ccol = (int32_t *)&conflict[br][bc + lc];
                vint32m1_t c = __riscv_vlse32_v_i32m1(ccol, stride_b, vl4);

                int32_t fill0 = __riscv_vmv_x_s_i32m1_i32(v);
                vint32m1_t v1 = __riscv_vslide1down_vx_i32m1(v, fill0, vl4);
                int32_t fill1 = __riscv_vmv_x_s_i32m1_i32(v1);
                vint32m1_t v2 = __riscv_vslide1down_vx_i32m1(v1, fill1, vl4);
                int32_t fill2 = __riscv_vmv_x_s_i32m1_i32(v2);
                vint32m1_t v3 = __riscv_vslide1down_vx_i32m1(v2, fill2, vl4);

                vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(v, v1, vl4);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(v, v2, vl4);
                vbool32_t m3 = __riscv_vmseq_vv_i32m1_b32(v, v3, vl4);

                c = __riscv_vadd_vx_i32m1_m(m1, c, 1, vl4);
                c = __riscv_vadd_vx_i32m1_m(m2, c, 1, vl4);
                c = __riscv_vadd_vx_i32m1_m(m3, c, 1, vl4);
                __riscv_vsse32_v_i32m1(ccol, stride_b, c, vl4);

                int b0 = col[0 * 8], b1 = col[1 * 8], b2 = col[2 * 8], b3 = col[3 * 8];
                if ((b0 == b1) || (b0 == b2) || (b0 == b3) || (b1 == b2) || (b1 == b3) || (b2 == b3)) {
                    has_conflict = 1;
                }
            }

            if (!has_conflict) {
                valid_blocks += 1;
            }
        }
    }

    return valid_blocks;
}

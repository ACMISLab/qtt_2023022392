/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3906
 * Dataset record id: teacher::codenet_954242f181159d06_variant_b::grounded_direct_v1
 * sample_id: codenet_954242f181159d06_variant_b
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
int count_row_quadruple_hits(const int *matrix, int rows, int cols, int target)
{
    int cnt = 0;

    if (!matrix || rows < 4 || cols < 4) {
        return 0;
    }

    for (int r = 0; r <= rows - 4; ++r) {
        for (int c = 0; c <= cols - 4; ++c) {
            int found = 0;
            for (int i = 0; i < 4 && !found; ++i) {
                for (int j = 0; j < 4 && !found; ++j) {
                    for (int k = 0; k < 4 && !found; ++k) {
                        for (int t = 0; t < 4; ++t) {
                            int v0 = matrix[(r + 0) * cols + (c + i)];
                            int v1 = matrix[(r + 1) * cols + (c + j)];
                            int v2 = matrix[(r + 2) * cols + (c + k)];
                            int v3 = matrix[(r + 3) * cols + (c + t)];
                            if (v0 + v1 + v2 + v3 == target) {
                                cnt++;
                                found = 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_row_quadruple_hits(const int *matrix, int rows, int cols, int target)
{
    int cnt = 0;

    if (!matrix || rows < 4 || cols < 4) {
        return 0;
    }

    for (int r = 0; r <= rows - 4; ++r) {
        const int *row0 = matrix + (r + 0) * cols;
        const int *row1 = matrix + (r + 1) * cols;
        const int *row2 = matrix + (r + 2) * cols;
        const int *row3 = matrix + (r + 3) * cols;

        int windows = cols - 3;
        for (int c = 0; c < windows; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(windows - c));

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t found = __riscv_vmsne_vv_i32m1_b32(vzero, vzero, vl);

            vint32m1_t r0_0 = __riscv_vle32_v_i32m1(row0 + c + 0, vl);
            vint32m1_t r0_1 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
            vint32m1_t r0_2 = __riscv_vle32_v_i32m1(row0 + c + 2, vl);
            vint32m1_t r0_3 = __riscv_vle32_v_i32m1(row0 + c + 3, vl);

            vint32m1_t r1_0 = __riscv_vle32_v_i32m1(row1 + c + 0, vl);
            vint32m1_t r1_1 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);
            vint32m1_t r1_2 = __riscv_vle32_v_i32m1(row1 + c + 2, vl);
            vint32m1_t r1_3 = __riscv_vle32_v_i32m1(row1 + c + 3, vl);

            vint32m1_t r2_0 = __riscv_vle32_v_i32m1(row2 + c + 0, vl);
            vint32m1_t r2_1 = __riscv_vle32_v_i32m1(row2 + c + 1, vl);
            vint32m1_t r2_2 = __riscv_vle32_v_i32m1(row2 + c + 2, vl);
            vint32m1_t r2_3 = __riscv_vle32_v_i32m1(row2 + c + 3, vl);

            vint32m1_t r3_0 = __riscv_vle32_v_i32m1(row3 + c + 0, vl);
            vint32m1_t r3_1 = __riscv_vle32_v_i32m1(row3 + c + 1, vl);
            vint32m1_t r3_2 = __riscv_vle32_v_i32m1(row3 + c + 2, vl);
            vint32m1_t r3_3 = __riscv_vle32_v_i32m1(row3 + c + 3, vl);

            for (int i = 0; i < 4; ++i) {
                vint32m1_t v0;
                switch (i) {
                case 0: v0 = r0_0; break;
                case 1: v0 = r0_1; break;
                case 2: v0 = r0_2; break;
                default: v0 = r0_3; break;
                }

                for (int j = 0; j < 4; ++j) {
                    vint32m1_t v1;
                    switch (j) {
                    case 0: v1 = r1_0; break;
                    case 1: v1 = r1_1; break;
                    case 2: v1 = r1_2; break;
                    default: v1 = r1_3; break;
                    }

                    vint32m1_t v01 = __riscv_vadd_vv_i32m1(v0, v1, vl);

                    for (int k = 0; k < 4; ++k) {
                        vint32m1_t v2;
                        switch (k) {
                        case 0: v2 = r2_0; break;
                        case 1: v2 = r2_1; break;
                        case 2: v2 = r2_2; break;
                        default: v2 = r2_3; break;
                        }

                        vint32m1_t v012 = __riscv_vadd_vv_i32m1(v01, v2, vl);

                        vbool32_t mhit0 = __riscv_vmseq_vx_i32m1_b32(__riscv_vadd_vv_i32m1(v012, r3_0, vl), target, vl);
                        vbool32_t mhit1 = __riscv_vmseq_vx_i32m1_b32(__riscv_vadd_vv_i32m1(v012, r3_1, vl), target, vl);
                        vbool32_t mhit2 = __riscv_vmseq_vx_i32m1_b32(__riscv_vadd_vv_i32m1(v012, r3_2, vl), target, vl);
                        vbool32_t mhit3 = __riscv_vmseq_vx_i32m1_b32(__riscv_vadd_vv_i32m1(v012, r3_3, vl), target, vl);

                        found = __riscv_vmor_mm_b32(found, mhit0, vl);
                        found = __riscv_vmor_mm_b32(found, mhit1, vl);
                        found = __riscv_vmor_mm_b32(found, mhit2, vl);
                        found = __riscv_vmor_mm_b32(found, mhit3, vl);
                    }
                }
            }

            cnt += (int)__riscv_vcpop_m_b32(found, vl);
            c += (int)vl;
        }
    }

    return cnt;
}

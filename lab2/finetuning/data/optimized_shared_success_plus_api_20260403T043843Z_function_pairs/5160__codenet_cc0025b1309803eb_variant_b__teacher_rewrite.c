/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5160
 * Dataset record id: teacher::codenet_cc0025b1309803eb_variant_b::grounded_direct_v1
 * sample_id: codenet_cc0025b1309803eb_variant_b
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
int count_shifted_matches_3x3(const int *mat_a, const int *mat_b, int rows, int cols) {
    int moved = 0;
    if (mat_a == 0 || mat_b == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int value = mat_a[r * cols + c];
            int found = 0;

            for (int dr = -1; dr <= 1 && !found; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    if (mat_b[nr * cols + nc] == value) {
                        if (nr != r || nc != c) {
                            ++moved;
                        }
                        found = 1;
                        break;
                    }
                }
            }
        }
    }

    return moved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_shifted_matches_3x3(const int *mat_a, const int *mat_b, int rows, int cols)
{
    int moved = 0;
    if (mat_a == 0 || mat_b == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int value = mat_a[r * cols + c];
                int found = 0;

                for (int dr = -1; dr <= 1 && !found; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        if (mat_b[nr * cols + nc] == value) {
                            if (nr != r || nc != c) {
                                ++moved;
                            }
                            found = 1;
                            break;
                        }
                    }
                }
            }
        }
        return moved;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int value = mat_a[r * cols + c];
            int found = 0;

            for (int dr = -1; dr <= 1 && !found; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    if (mat_b[nr * cols + nc] == value) {
                        if (nr != r || nc != c) {
                            ++moved;
                        }
                        found = 1;
                        break;
                    }
                }
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int value = mat_a[r * cols + c];
            int found = 0;

            for (int dr = -1; dr <= 1 && !found; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    if (mat_b[nr * cols + nc] == value) {
                        if (nr != r || nc != c) {
                            ++moved;
                        }
                        found = 1;
                        break;
                    }
                }
            }
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t va = __riscv_vle32_v_i32m1(mat_a + r * cols + c, vl);
            vbool32_t found = __riscv_vmclr_m_b32(vl);

            const int *b_row_m1 = mat_b + (r - 1) * cols + c;
            const int *b_row_0 = mat_b + r * cols + c;
            const int *b_row_p1 = mat_b + (r + 1) * cols + c;

            vbool32_t meq;
            vbool32_t new_match;
            vint32m1_t vb;

            vb = __riscv_vle32_v_i32m1(b_row_m1 - 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_m1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_m1 + 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_0 - 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_0 + 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_p1 - 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_p1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            vb = __riscv_vle32_v_i32m1(b_row_p1 + 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            new_match = __riscv_vmandn_mm_b32(meq, found, vl);
            moved += (int)__riscv_vcpop_m_b32(new_match, vl);
            found = __riscv_vmor_mm_b32(found, meq, vl);

            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            int value = mat_a[r * cols + c_right];
            int found_scalar = 0;

            for (int dr = -1; dr <= 1 && !found_scalar; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c_right + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    if (mat_b[nr * cols + nc] == value) {
                        if (nr != r || nc != c_right) {
                            ++moved;
                        }
                        found_scalar = 1;
                        break;
                    }
                }
            }
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int value = mat_a[r * cols + c];
            int found = 0;

            for (int dr = -1; dr <= 1 && !found; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    if (mat_b[nr * cols + nc] == value) {
                        if (nr != r || nc != c) {
                            ++moved;
                        }
                        found = 1;
                        break;
                    }
                }
            }
        }
    }

    return moved;
}

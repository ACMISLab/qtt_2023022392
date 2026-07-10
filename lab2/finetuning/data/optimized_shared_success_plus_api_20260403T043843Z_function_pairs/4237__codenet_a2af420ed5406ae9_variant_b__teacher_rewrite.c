/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4237
 * Dataset record id: teacher::codenet_a2af420ed5406ae9_variant_b::grounded_direct_v1
 * sample_id: codenet_a2af420ed5406ae9_variant_b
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
int normalize_blocks_by_gcd(int *matrix, int rows, int cols, int block_rows, int block_cols) {
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int modified = 0;
    int br = 0;

    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int g = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = matrix[r * cols + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int x = g;
                            int y = v;
                            while (y != 0) {
                                int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g > 1) {
                r = br;
                while (r < r_end) {
                    int c = bc;
                    while (c < c_end) {
                        int idx = r * cols + c;
                        int old_v = matrix[idx];
                        int new_v = old_v / g;
                        if (new_v != old_v) {
                            matrix[idx] = new_v;
                            modified++;
                        }
                        c++;
                    }
                    r++;
                }
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return modified;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_blocks_by_gcd(int *matrix, int rows, int cols, int block_rows, int block_cols)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int modified = 0;
    int br = 0;

    while (br < rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int g = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int v = matrix[r * cols + c];
                    if (v < 0) {
                        v = -v;
                    }

                    if (v != 0) {
                        if (g == 0) {
                            g = v;
                        } else {
                            int x = g;
                            int y = v;
                            while (y != 0) {
                                int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    c++;
                }
                r++;
            }

            if (g > 1) {
                const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(c_end - bc));
                const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                vint32m1_t vmod_acc = vzero;

                r = br;
                while (r < r_end) {
                    int *row = matrix + (ptrdiff_t)r * (ptrdiff_t)cols + bc;
                    int c = 0;
                    while (bc + c < c_end) {
                        const int rem = c_end - (bc + c);
                        const vbool32_t m_active =
                            __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned int)rem, vlmax);

                        const vint32m1_t v_old = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(row + c), vlmax);
                        const vint32m1_t v_new = __riscv_vdiv_vx_i32m1(v_old, g, vlmax);

                        vbool32_t mchg = __riscv_vmsne_vv_i32m1_b32(v_new, v_old, vlmax);
                        mchg = __riscv_vmand_mm_b32(m_active, mchg, vlmax);

                        const vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, mchg, vlmax);
                        vmod_acc = __riscv_vadd_vv_i32m1(vmod_acc, vinc, vlmax);

                        __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(row + c), v_new, vlmax);

                        c += (int)vlmax;
                    }
                    r++;
                }

                const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmod_acc, vzero, vlmax);
                modified += __riscv_vmv_x_s_i32m1_i32(vred);
            }

            bc += block_cols;
        }

        br += block_rows;
    }

    return modified;
}

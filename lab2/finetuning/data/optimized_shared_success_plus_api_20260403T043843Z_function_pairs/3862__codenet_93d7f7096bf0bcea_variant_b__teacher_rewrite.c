/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3862
 * Dataset record id: teacher::codenet_93d7f7096bf0bcea_variant_b::grounded_direct_v1
 * sample_id: codenet_93d7f7096bf0bcea_variant_b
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
int gcd_neighborhood_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int center = matrix[r * cols + c];
            if (center < 0) {
                center = -center;
            }

            int sum = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            int neighbor = matrix[rr * cols + cc];
                            if (neighbor < 0) {
                                neighbor = -neighbor;
                            }

                            int a = center;
                            int b = neighbor;
                            while (b > 0) {
                                int rem = a % b;
                                a = b;
                                b = rem;
                            }
                            sum += a;
                        }
                        dc++;
                    }
                }
                dr++;
            }

            out[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_neighborhood_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                if (center < 0) {
                    center = -center;
                }

                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    const int rr = r + dr;
                    if ((unsigned)rr < (unsigned)rows) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            const int cc = c + dc;
                            if ((unsigned)cc < (unsigned)cols) {
                                int neighbor = matrix[rr * cols + cc];
                                if (neighbor < 0) {
                                    neighbor = -neighbor;
                                }

                                int a = center;
                                int b = neighbor;
                                while (b > 0) {
                                    const int rem = a % b;
                                    a = b;
                                    b = rem;
                                }
                                sum += a;
                            }
                        }
                    }
                }

                out[r * cols + c] = sum;
            }
        }
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                if (center < 0) {
                    center = -center;
                }

                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    const int rr = r + dr;
                    if ((unsigned)rr < (unsigned)rows) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            const int cc = c + dc;
                            if ((unsigned)cc < (unsigned)cols) {
                                int neighbor = matrix[rr * cols + cc];
                                if (neighbor < 0) {
                                    neighbor = -neighbor;
                                }

                                int a = center;
                                int b = neighbor;
                                while (b > 0) {
                                    const int rem = a % b;
                                    a = b;
                                    b = rem;
                                }
                                sum += a;
                            }
                        }
                    }
                }

                out[r * cols + c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            int center = matrix[r * cols + c];
            if (center < 0) {
                center = -center;
            }
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int rr = r + dr;
                if ((unsigned)rr < (unsigned)rows) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        const int cc = c + dc;
                        if ((unsigned)cc < (unsigned)cols) {
                            int neighbor = matrix[rr * cols + cc];
                            if (neighbor < 0) {
                                neighbor = -neighbor;
                            }
                            int a = center;
                            int b = neighbor;
                            while (b > 0) {
                                const int rem = a % b;
                                a = b;
                                b = rem;
                            }
                            sum += a;
                        }
                    }
                }
            }
            out[r * cols + c] = sum;
        }

        for (int c = 1; c < cols - 1;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(matrix + r * cols + c), vl);
            const vbool32_t cneg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            const vint32m1_t nc = __riscv_vsub_vv_i32m1(vzero, vcenter, vl);
            vcenter = __riscv_vmerge_vvm_i32m1(vcenter, nc, cneg, vl);

            vint32m1_t vsum = vcenter;

            for (int dr = -1; dr <= 1; ++dr) {
                const int rr = r + dr;
                const int *rowp = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }

                    vint32m1_t vnb = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c + dc), vl);
                    const vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    const vint32m1_t nnb = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vnb = __riscv_vmerge_vvm_i32m1(vnb, nnb, nneg, vl);

                    vint32m1_t ga = vcenter;
                    vint32m1_t gb = vnb;
                    vbool32_t active = __riscv_vmsne_vx_i32m1_b32(gb, 0, vl);
                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        const vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, ga, gb, vl);
                        ga = __riscv_vmerge_vvm_i32m1(ga, gb, active, vl);
                        gb = __riscv_vmerge_vvm_i32m1(gb, rem, active, vl);
                        active = __riscv_vmsne_vx_i32m1_b32(gb, 0, vl);
                    }

                    vsum = __riscv_vadd_vv_i32m1(vsum, ga, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + r * cols + c), vsum, vl);
            c += (int)vl;
        }

        {
            int c = cols - 1;
            int center = matrix[r * cols + c];
            if (center < 0) {
                center = -center;
            }
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int rr = r + dr;
                if ((unsigned)rr < (unsigned)rows) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        const int cc = c + dc;
                        if ((unsigned)cc < (unsigned)cols) {
                            int neighbor = matrix[rr * cols + cc];
                            if (neighbor < 0) {
                                neighbor = -neighbor;
                            }
                            int a = center;
                            int b = neighbor;
                            while (b > 0) {
                                const int rem = a % b;
                                a = b;
                                b = rem;
                            }
                            sum += a;
                        }
                    }
                }
            }
            out[r * cols + c] = sum;
        }
    }

    return 0;
}

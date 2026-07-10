/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1384
 * Dataset record id: teacher::codenet_318d2be33a41c64f_variant_b::grounded_direct_v1
 * sample_id: codenet_318d2be33a41c64f_variant_b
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
void compute_prime_neighbor_counts(const int *grid, int rows, int cols, int *out)
{
    if (!grid || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int v = grid[nr * cols + nc];
                    if (v <= 1) {
                        continue;
                    }

                    int is_prime = 1;
                    for (int d = 2; (long long)d * d <= (long long)v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }

                    count += is_prime;
                }
            }

            out[r * cols + c] = count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_prime_neighbor_counts(const int *grid, int rows, int cols, int *out)
{
    if (!grid || !out || rows <= 0 || cols <= 0) {
        return;
    }

    extern void *malloc(size_t);
    extern void free(void *);

    size_t total = (size_t)rows * (size_t)cols;
    int32_t *prime = (int32_t *)malloc(total * sizeof(int32_t));
    if (!prime) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int v = grid[nr * cols + nc];
                        if (v <= 1) {
                            continue;
                        }
                        int is_prime = 1;
                        for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
                            if (v % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                        count += is_prime;
                    }
                }
                out[r * cols + c] = count;
            }
        }
        return;
    }

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(grid + idx), vl);

        vbool32_t prime_m = __riscv_vmsge_vx_i32m1_b32(v, 2, vl);

        vint32m1_t vmax_vec = __riscv_vredmax_vs_i32m1_i32m1(v, v, vl);
        int max_v = __riscv_vmv_x_s_i32m1_i32(vmax_vec);

        if (max_v >= 4) {
            for (int d = 2; (long long)d * (long long)d <= (long long)max_v; ++d) {
                int dd = d * d;
                vbool32_t ge_dd = __riscv_vmsge_vx_i32m1_b32(v, dd, vl);
                vbool32_t check = __riscv_vmand_mm_b32(prime_m, ge_dd, vl);

                vint32m1_t rem = __riscv_vrem_vx_i32m1(v, d, vl);
                vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);

                vbool32_t hit = __riscv_vmand_mm_b32(check, div0, vl);
                prime_m = __riscv_vmand_mm_b32(prime_m, __riscv_vmnot_m_b32(hit, vl), vl);
            }
        }

        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t flags = __riscv_vmerge_vvm_i32m1(zeros, ones, prime_m, vl);
        __riscv_vse32_v_i32m1(prime + idx, flags, vl);

        idx += vl;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int count = 0;
                int rmin = (r > 0) ? (r - 1) : r;
                int rmax = (r + 1 < rows) ? (r + 1) : r;
                int cmin = (c > 0) ? (c - 1) : c;
                int cmax = (c + 1 < cols) ? (c + 1) : c;
                for (int nr = rmin; nr <= rmax; ++nr) {
                    const int32_t *prow = prime + nr * cols;
                    for (int nc = cmin; nc <= cmax; ++nc) {
                        count += (int)prow[nc];
                    }
                }
                out[r * cols + c] = count;
            }
        }
        free(prime);
        return;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int count = 0;
            int rmin = 0;
            int rmax = 1;
            int cmin = (c > 0) ? (c - 1) : c;
            int cmax = (c + 1 < cols) ? (c + 1) : c;
            for (int nr = rmin; nr <= rmax; ++nr) {
                const int32_t *prow = prime + nr * cols;
                for (int nc = cmin; nc <= cmax; ++nc) {
                    count += (int)prow[nc];
                }
            }
            out[c] = count;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int count = 0;
            int rmin = rows - 2;
            int rmax = rows - 1;
            int cmin = (c > 0) ? (c - 1) : c;
            int cmax = (c + 1 < cols) ? (c + 1) : c;
            for (int nr = rmin; nr <= rmax; ++nr) {
                const int32_t *prow = prime + nr * cols;
                for (int nc = cmin; nc <= cmax; ++nc) {
                    count += (int)prow[nc];
                }
            }
            out[r * cols + c] = count;
        }
    }

    for (int r = 1; r <= rows - 2; ++r) {
        {
            int c = 0;
            int count = 0;
            int cmin = 0;
            int cmax = (cols > 1) ? 1 : 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                const int32_t *prow = prime + nr * cols;
                for (int nc = cmin; nc <= cmax; ++nc) {
                    count += (int)prow[nc];
                }
            }
            out[r * cols + c] = count;
        }

        {
            int c = cols - 1;
            int count = 0;
            int cmin = (cols > 1) ? (cols - 2) : 0;
            int cmax = cols - 1;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                const int32_t *prow = prime + nr * cols;
                for (int nc = cmin; nc <= cmax; ++nc) {
                    count += (int)prow[nc];
                }
            }
            out[r * cols + c] = count;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int32_t *p0 = prime + (r - 1) * cols + c;
            const int32_t *p1 = prime + (r + 0) * cols + c;
            const int32_t *p2 = prime + (r + 1) * cols + c;

            vint32m1_t a0 = __riscv_vle32_v_i32m1(p0 - 1, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(p0 + 0, vl);
            vint32m1_t c0 = __riscv_vle32_v_i32m1(p0 + 1, vl);
            vint32m1_t s0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, b0, vl), c0, vl);

            vint32m1_t a1 = __riscv_vle32_v_i32m1(p1 - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(p1 + 0, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(p1 + 1, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a1, b1, vl), c1, vl);

            vint32m1_t a2 = __riscv_vle32_v_i32m1(p2 - 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(p2 + 0, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(p2 + 1, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a2, b2, vl), c2, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(s0, s1, vl), s2, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + r * cols + c), sumv, vl);

            c += (int)vl;
        }
    }

    free(prime);
}

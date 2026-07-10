/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7255
 * Dataset record id: teacher::codenet_2f543d5af0118735_variant_b::grounded_direct_v1
 * sample_id: codenet_2f543d5af0118735_variant_b
 * split: test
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
int neighborhood_cross_match_2d(const int *a, const int *b, int rows, int cols, int stride) {
    int hits = 0;
    int bi, bj, i, j, di, dj;

    for (bi = 0; bi < rows; bi += 2) {
        int i_end = bi + 2;
        if (i_end > rows) {
            i_end = rows;
        }

        for (bj = 0; bj < cols; bj += 2) {
            int j_end = bj + 2;
            if (j_end > cols) {
                j_end = cols;
            }

            for (i = bi; i < i_end; ++i) {
                const int *row_a = a + i * stride;
                for (j = bj; j < j_end; ++j) {
                    int v = row_a[j];

                    for (di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        const int *row_b = b + ni * stride;
                        for (dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            if (di == 0 && dj == 0) {
                                continue;
                            }

                            if (v == row_b[nj]) {
                                ++hits;
                            }
                        }
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_cross_match_2d(const int *a, const int *b, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int64_t hits = 0;

    for (int i = 0; i < rows; ++i) {
        const int *row_a = a + (ptrdiff_t)i * (ptrdiff_t)stride;

        if (cols < 3) {
            for (int j = 0; j < cols; ++j) {
                int v = row_a[j];
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if ((unsigned)ni >= (unsigned)rows) {
                        continue;
                    }
                    const int *row_b = b + (ptrdiff_t)ni * (ptrdiff_t)stride;
                    for (int dj = -1; dj <= 1; ++dj) {
                        if (di == 0 && dj == 0) {
                            continue;
                        }
                        int nj = j + dj;
                        if ((unsigned)nj >= (unsigned)cols) {
                            continue;
                        }
                        hits += (v == row_b[nj]);
                    }
                }
            }
            continue;
        }

        {
            int j = 0;
            int v = row_a[j];
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if ((unsigned)ni >= (unsigned)rows) {
                    continue;
                }
                const int *row_b = b + (ptrdiff_t)ni * (ptrdiff_t)stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    if (di == 0 && dj == 0) {
                        continue;
                    }
                    int nj = j + dj;
                    if ((unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    hits += (v == row_b[nj]);
                }
            }
        }

        {
            int j = cols - 1;
            int v = row_a[j];
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if ((unsigned)ni >= (unsigned)rows) {
                    continue;
                }
                const int *row_b = b + (ptrdiff_t)ni * (ptrdiff_t)stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    if (di == 0 && dj == 0) {
                        continue;
                    }
                    int nj = j + dj;
                    if ((unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    hits += (v == row_b[nj]);
                }
            }
        }

        const int *rowm = (i > 0) ? (b + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride) : 0;
        const int *row0 = b + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *rowp = (i + 1 < rows) ? (b + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride) : 0;

        const int j_end = cols - 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(j_end - 1));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = 1; j < j_end;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row_a + j), vl);

            if (rowm) {
                vint32m1_t vb0 = __riscv_vle32_v_i32m1((const int32_t *)(rowm + (j - 1)), vl);
                vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(va, vb0, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m0, vacc, 1, vl);

                vint32m1_t vb1 = __riscv_vle32_v_i32m1((const int32_t *)(rowm + (j + 0)), vl);
                vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(va, vb1, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m1, vacc, 1, vl);

                vint32m1_t vb2 = __riscv_vle32_v_i32m1((const int32_t *)(rowm + (j + 1)), vl);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(va, vb2, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m2, vacc, 1, vl);
            }

            {
                vint32m1_t vb0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (j - 1)), vl);
                vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(va, vb0, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m0, vacc, 1, vl);

                vint32m1_t vb2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (j + 1)), vl);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(va, vb2, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m2, vacc, 1, vl);
            }

            if (rowp) {
                vint32m1_t vb0 = __riscv_vle32_v_i32m1((const int32_t *)(rowp + (j - 1)), vl);
                vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(va, vb0, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m0, vacc, 1, vl);

                vint32m1_t vb1 = __riscv_vle32_v_i32m1((const int32_t *)(rowp + (j + 0)), vl);
                vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(va, vb1, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m1, vacc, 1, vl);

                vint32m1_t vb2 = __riscv_vle32_v_i32m1((const int32_t *)(rowp + (j + 1)), vl);
                vbool32_t m2 = __riscv_vmseq_vv_i32m1_b32(va, vb2, vl);
                vacc = __riscv_vadd_vx_i32m1_m(m2, vacc, 1, vl);
            }

            j += (int)vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
        hits += (int64_t)__riscv_vmv_x_s_i32m1_i32(red);
    }

    return (int)hits;
}

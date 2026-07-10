/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2381
 * Dataset record id: teacher::codenet_564ed530c4a839f7_variant_b::grounded_direct_v1
 * sample_id: codenet_564ed530c4a839f7_variant_b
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
void prime_neighbor_accumulate(const int *matrix, int rows, int cols, int *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = matrix[rr * cols + cc];
                    int is_prime = (v >= 2);

                    for (int d = 2; is_prime && d * d <= v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                        }
                    }

                    if (is_prime) {
                        int weight = (dr == 0 && dc == 0) ? 3 : ((dr == 0 || dc == 0) ? 2 : 1);
                        sum += weight * v;
                    }
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int *prime_prev = (int *)malloc((size_t)cols * sizeof(int));
    int *prime_cur = (int *)malloc((size_t)cols * sizeof(int));
    int *prime_next = (int *)malloc((size_t)cols * sizeof(int));

    if (!prime_prev || !prime_cur || !prime_next) {
        free(prime_prev);
        free(prime_cur);
        free(prime_next);

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = matrix[rr * cols + cc];
                        int is_prime = (v >= 2);
                        for (int d = 2; is_prime && d * d <= v; ++d) {
                            if (v % d == 0) {
                                is_prime = 0;
                            }
                        }
                        if (is_prime) {
                            int weight = (dr == 0 && dc == 0) ? 3 : ((dr == 0 || dc == 0) ? 2 : 1);
                            sum += weight * v;
                        }
                    }
                }
                out[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        prime_prev[c] = 0;
    }

    {
        const int *row_ptr = matrix;
        for (int c = 0; c < cols; ++c) {
            int v = row_ptr[c];
            int is_prime = (v >= 2);
            for (int d = 2; is_prime && d * d <= v; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                }
            }
            prime_cur[c] = is_prime ? v : 0;
        }
    }
    if (rows > 1) {
        const int *row_ptr = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int v = row_ptr[c];
            int is_prime = (v >= 2);
            for (int d = 2; is_prime && d * d <= v; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                }
            }
            prime_next[c] = is_prime ? v : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            prime_next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;

        if (cols == 1) {
            out_row[0] = 3 * prime_cur[0] + 2 * (prime_prev[0] + prime_next[0]);
        } else {
            out_row[0] =
                3 * prime_cur[0] + 2 * (prime_prev[0] + prime_next[0] + prime_cur[1]) + (prime_prev[1] + prime_next[1]);

            int c = 1;
            const int end = cols - 1;
            while (c < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

                const int32_t *pcur = (const int32_t *)(prime_cur + c);
                const int32_t *pprev = (const int32_t *)(prime_prev + c);
                const int32_t *pnext = (const int32_t *)(prime_next + c);

                vint32m1_t vcenter = __riscv_vle32_v_i32m1(pcur, vl);
                vint32m1_t vn = __riscv_vle32_v_i32m1(pprev, vl);
                vint32m1_t vs = __riscv_vle32_v_i32m1(pnext, vl);

                vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(prime_cur + c - 1), vl);
                vint32m1_t ve = __riscv_vle32_v_i32m1((const int32_t *)(prime_cur + c + 1), vl);

                vint32m1_t vnw = __riscv_vle32_v_i32m1((const int32_t *)(prime_prev + c - 1), vl);
                vint32m1_t vne = __riscv_vle32_v_i32m1((const int32_t *)(prime_prev + c + 1), vl);
                vint32m1_t vsw = __riscv_vle32_v_i32m1((const int32_t *)(prime_next + c - 1), vl);
                vint32m1_t vse = __riscv_vle32_v_i32m1((const int32_t *)(prime_next + c + 1), vl);

                vint32m1_t vsum = __riscv_vmul_vx_i32m1(vcenter, 3, vl);

                vint32m1_t vcard = __riscv_vadd_vv_i32m1(vn, vs, vl);
                vcard = __riscv_vadd_vv_i32m1(vcard, vw, vl);
                vcard = __riscv_vadd_vv_i32m1(vcard, ve, vl);
                vcard = __riscv_vmul_vx_i32m1(vcard, 2, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vcard, vl);

                vint32m1_t vdiag = __riscv_vadd_vv_i32m1(vnw, vne, vl);
                vdiag = __riscv_vadd_vv_i32m1(vdiag, vsw, vl);
                vdiag = __riscv_vadd_vv_i32m1(vdiag, vse, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdiag, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);
                c += (int)vl;
            }

            const int last = cols - 1;
            out_row[last] = 3 * prime_cur[last] + 2 * (prime_prev[last] + prime_next[last] + prime_cur[last - 1]) +
                            (prime_prev[last - 1] + prime_next[last - 1]);
        }

        if (r + 1 < rows) {
            int *tmp = prime_prev;
            prime_prev = prime_cur;
            prime_cur = prime_next;
            prime_next = tmp;

            if (r + 2 < rows) {
                const int *row_ptr = matrix + (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    int v = row_ptr[c];
                    int is_prime = (v >= 2);
                    for (int d = 2; is_prime && d * d <= v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_next[c] = is_prime ? v : 0;
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    prime_next[c] = 0;
                }
            }
        }
    }

    free(prime_prev);
    free(prime_cur);
    free(prime_next);
}

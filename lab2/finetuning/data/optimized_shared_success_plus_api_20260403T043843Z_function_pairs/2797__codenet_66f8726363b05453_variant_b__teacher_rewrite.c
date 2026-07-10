/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2797
 * Dataset record id: teacher::codenet_66f8726363b05453_variant_b::grounded_direct_v1
 * sample_id: codenet_66f8726363b05453_variant_b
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
int process_blocks_with_neighborhood_sum(const int *a, int rows, int cols, int block_h, int block_w, int forbidden, int *out) {
    if (!a || !out || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    int computed = 0;

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int has_forbidden = 0;
            for (int r = br; r < r_end && !has_forbidden; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    if (a[base + c] == forbidden) {
                        has_forbidden = 1;
                        break;
                    }
                }
            }

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;

                    if (has_forbidden) {
                        out[idx] = 0;
                        continue;
                    }

                    int sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) continue;
                        int nbase = nr * cols;
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) continue;
                            sum += a[nbase + nc];
                        }
                    }

                    out[idx] = sum;
                    ++computed;
                }
            }
        }
    }

    return computed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_blocks_with_neighborhood_sum(const int *a, int rows, int cols, int block_h, int block_w, int forbidden, int *out)
{
    if (!a || !out || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }

    const int cols_last = cols - 1;
    int computed = 0;

    for (int br = 0; br < rows; br += block_h) {
        for (int bc = 0; bc < cols; bc += block_w) {
            int r_end = br + block_h;
            int c_end = bc + block_w;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            int has_forbidden = 0;
            for (int r = br; r < r_end && !has_forbidden; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    if (a[base + c] == forbidden) {
                        has_forbidden = 1;
                        break;
                    }
                }
            }

            if (has_forbidden) {
                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    int c = bc;
                    while (c < c_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(out + base + c), vz, vl);
                        c += (int)vl;
                    }
                }
                continue;
            }

            computed += (r_end - br) * (c_end - bc);

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;

                if (r <= 0 || r >= rows - 1) {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = 0;
                        for (int nr = r - 1; nr <= r + 1; ++nr) {
                            if (nr < 0 || nr >= rows) continue;
                            int nbase = nr * cols;
                            for (int nc = c - 1; nc <= c + 1; ++nc) {
                                if (nc < 0 || nc >= cols) continue;
                                sum += a[nbase + nc];
                            }
                        }
                        out[base + c] = sum;
                    }
                    continue;
                }

                int c = bc;

                int left_end = c_end < 1 ? c_end : 1;
                for (; c < left_end; ++c) {
                    int sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        int nbase = nr * cols;
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) continue;
                            sum += a[nbase + nc];
                        }
                    }
                    out[base + c] = sum;
                }

                const int *row0 = a + base;
                const int *rowm1 = row0 - cols;
                const int *rowp1 = row0 + cols;

                int interior_end = c_end < cols_last ? c_end : cols_last;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    const int32_t *pm1 = (const int32_t *)(rowm1 + c - 1);
                    const int32_t *p0 = (const int32_t *)(row0 + c - 1);
                    const int32_t *pp1 = (const int32_t *)(rowp1 + c - 1);

                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    vint32m1_t v = __riscv_vle32_v_i32m1(pm1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    v = __riscv_vle32_v_i32m1(pm1 + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    v = __riscv_vle32_v_i32m1(pm1 + 2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);

                    v = __riscv_vle32_v_i32m1(p0, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    v = __riscv_vle32_v_i32m1(p0 + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    v = __riscv_vle32_v_i32m1(p0 + 2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);

                    v = __riscv_vle32_v_i32m1(pp1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    v = __riscv_vle32_v_i32m1(pp1 + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    v = __riscv_vle32_v_i32m1(pp1 + 2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out + base + c), vsum, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int sum = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        int nbase = nr * cols;
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) continue;
                            sum += a[nbase + nc];
                        }
                    }
                    out[base + c] = sum;
                }
            }
        }
    }

    return computed;
}

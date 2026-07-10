/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6872
 * Dataset record id: teacher::codenet_6e247e833e65ef2d_variant_b::grounded_direct_v1
 * sample_id: codenet_6e247e833e65ef2d_variant_b
 * split: val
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
int build_disagreement_heatmap(const int *lhs, const int *rhs, int *heat, int rows, int cols, int block_size)
{
    int mismatches = 0;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int center = i * cols + j;
                    int local = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        int base = ni * cols;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            int idx = base + nj;
                            local += (lhs[idx] != rhs[idx]);
                        }
                    }

                    if (lhs[center] != rhs[center]) {
                        ++mismatches;
                    }
                    heat[center] = local;
                }
            }
        }
    }

    return mismatches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_disagreement_heatmap(const int *lhs, const int *rhs, int *heat, int rows, int cols, int block_size)
{
    int mismatches = 0;
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 16;
    }
    (void)block_size;

    int *row_prev = (int *)__builtin_malloc((size_t)cols * sizeof(int));
    int *row_cur = (int *)__builtin_malloc((size_t)cols * sizeof(int));
    int *row_next = (int *)__builtin_malloc((size_t)cols * sizeof(int));

    if (row_prev == 0 || row_cur == 0 || row_next == 0) {
        if (row_prev) {
            __builtin_free(row_prev);
        }
        if (row_cur) {
            __builtin_free(row_cur);
        }
        if (row_next) {
            __builtin_free(row_next);
        }

        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int center = i * cols + j;
                int local = 0;

                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }

                    int base = ni * cols;
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        int idx = base + nj;
                        local += (lhs[idx] != rhs[idx]);
                    }
                }

                if (lhs[center] != rhs[center]) {
                    ++mismatches;
                }
                heat[center] = local;
            }
        }

        return mismatches;
    }

    {
        int base0 = 0;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(lhs + base0 + j), vl);
            vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(rhs + base0 + j), vl);
            vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vlhs, vrhs, vl);
            mismatches += (int)__riscv_vcpop_m_b32(mm, vl);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vm = __riscv_vmerge_vvm_i32m1(v0, v1, mm, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row_cur + j), vm, vl);
            j += (int)vl;
        }
    }

    if (rows == 1) {
        if (cols == 1) {
            heat[0] = row_cur[0];
        } else {
            heat[0] = row_cur[0] + row_cur[1];
            int j = 1;
            const int end = cols - 1;
            while (j < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
                vint32m1_t l = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
                vint32m1_t c = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
                vint32m1_t r = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);
                vint32m1_t s = __riscv_vadd_vv_i32m1(l, c, vl);
                s = __riscv_vadd_vv_i32m1(s, r, vl);
                __riscv_vse32_v_i32m1((int32_t *)(heat + j), s, vl);
                j += (int)vl;
            }
            heat[cols - 1] = row_cur[cols - 1] + row_cur[cols - 2];
        }

        __builtin_free(row_prev);
        __builtin_free(row_cur);
        __builtin_free(row_next);
        return mismatches;
    }

    {
        int base1 = cols;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(lhs + base1 + j), vl);
            vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(rhs + base1 + j), vl);
            vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vlhs, vrhs, vl);
            mismatches += (int)__riscv_vcpop_m_b32(mm, vl);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vm = __riscv_vmerge_vvm_i32m1(v0, v1, mm, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row_next + j), vm, vl);
            j += (int)vl;
        }
    }

    {
        if (cols == 1) {
            heat[0] = row_cur[0] + row_next[0];
        } else {
            heat[0] = row_cur[0] + row_next[0] + row_cur[1] + row_next[1];

            int j = 1;
            const int end = cols - 1;
            while (j < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));

                vint32m1_t cl = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
                vint32m1_t cc = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
                vint32m1_t cr = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);

                vint32m1_t nl = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j - 1)), vl);
                vint32m1_t nc = __riscv_vle32_v_i32m1((const int32_t *)(row_next + j), vl);
                vint32m1_t nr = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j + 1)), vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(cl, cc, vl);
                s = __riscv_vadd_vv_i32m1(s, cr, vl);
                s = __riscv_vadd_vv_i32m1(s, nl, vl);
                s = __riscv_vadd_vv_i32m1(s, nc, vl);
                s = __riscv_vadd_vv_i32m1(s, nr, vl);

                __riscv_vse32_v_i32m1((int32_t *)(heat + j), s, vl);
                j += (int)vl;
            }

            heat[cols - 1] = row_cur[cols - 1] + row_next[cols - 1] + row_cur[cols - 2] + row_next[cols - 2];
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        int *tmp = row_prev;
        row_prev = row_cur;
        row_cur = row_next;
        row_next = tmp;

        {
            int base = (i + 1) * cols;
            for (int j = 0; j < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(lhs + base + j), vl);
                vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(rhs + base + j), vl);
                vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vlhs, vrhs, vl);
                mismatches += (int)__riscv_vcpop_m_b32(mm, vl);
                vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vm = __riscv_vmerge_vvm_i32m1(v0, v1, mm, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_next + j), vm, vl);
                j += (int)vl;
            }
        }

        int out_base = i * cols;

        if (cols == 1) {
            heat[out_base] = row_prev[0] + row_cur[0] + row_next[0];
            continue;
        }

        {
            int local0 = row_prev[0] + row_cur[0] + row_next[0];
            local0 += row_prev[1] + row_cur[1] + row_next[1];
            heat[out_base] = local0;
        }

        if (cols > 2) {
            int j = 1;
            const int end = cols - 1;
            while (j < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));

                vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j - 1)), vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + j), vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j + 1)), vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j - 1)), vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + j), vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j + 1)), vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(p0, p1, vl);
                s = __riscv_vadd_vv_i32m1(s, p2, vl);
                s = __riscv_vadd_vv_i32m1(s, c0, vl);
                s = __riscv_vadd_vv_i32m1(s, c1, vl);
                s = __riscv_vadd_vv_i32m1(s, c2, vl);
                s = __riscv_vadd_vv_i32m1(s, n0, vl);
                s = __riscv_vadd_vv_i32m1(s, n1, vl);
                s = __riscv_vadd_vv_i32m1(s, n2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(heat + out_base + j), s, vl);
                j += (int)vl;
            }
        }

        {
            int jr = cols - 1;
            int localr = row_prev[jr] + row_cur[jr] + row_next[jr];
            localr += row_prev[jr - 1] + row_cur[jr - 1] + row_next[jr - 1];
            heat[out_base + jr] = localr;
        }
    }

    {
        int *tmp = row_prev;
        row_prev = row_cur;
        row_cur = row_next;
        row_next = tmp;

        int out_base = (rows - 1) * cols;

        if (cols == 1) {
            heat[out_base] = row_prev[0] + row_cur[0];
        } else {
            heat[out_base] = row_prev[0] + row_cur[0] + row_prev[1] + row_cur[1];

            int j = 1;
            const int end = cols - 1;
            while (j < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));

                vint32m1_t pl = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j - 1)), vl);
                vint32m1_t pc = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + j), vl);
                vint32m1_t pr = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j + 1)), vl);

                vint32m1_t cl = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
                vint32m1_t cc = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
                vint32m1_t cr = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(pl, pc, vl);
                s = __riscv_vadd_vv_i32m1(s, pr, vl);
                s = __riscv_vadd_vv_i32m1(s, cl, vl);
                s = __riscv_vadd_vv_i32m1(s, cc, vl);
                s = __riscv_vadd_vv_i32m1(s, cr, vl);

                __riscv_vse32_v_i32m1((int32_t *)(heat + out_base + j), s, vl);
                j += (int)vl;
            }

            heat[out_base + (cols - 1)] = row_prev[cols - 1] + row_cur[cols - 1] + row_prev[cols - 2] + row_cur[cols - 2];
        }
    }

    __builtin_free(row_prev);
    __builtin_free(row_cur);
    __builtin_free(row_next);
    return mismatches;
}

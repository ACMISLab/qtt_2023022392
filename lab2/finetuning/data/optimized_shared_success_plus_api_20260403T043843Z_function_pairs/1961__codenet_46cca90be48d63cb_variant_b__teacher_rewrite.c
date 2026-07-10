/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1961
 * Dataset record id: teacher::codenet_46cca90be48d63cb_variant_b::grounded_direct_v1
 * sample_id: codenet_46cca90be48d63cb_variant_b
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
void bucketed_matrix_relaxation(const int *input, int *output, int *scratch, int rows, int cols, int nop)
{
    int i;
    int pass;
    int *cur;
    int *next;

    if (!input || !output || !scratch || rows <= 0 || cols <= 0) {
        return;
    }

    for (i = 0; i < rows * cols; ++i) {
        output[i] = input[i];
    }

    if (nop <= 0) {
        return;
    }

    cur = output;
    next = scratch;

    for (pass = 0; pass < nop; ++pass) {
        int bucket_count[10];
        int br, bc, r, c;

        for (i = 0; i < 10; ++i) {
            bucket_count[i] = 0;
        }

        for (br = 0; br < rows; br += 4) {
            int br_end = br + 4;
            if (br_end > rows) {
                br_end = rows;
            }

            for (bc = 0; bc < cols; bc += 4) {
                int bc_end = bc + 4;
                if (bc_end > cols) {
                    bc_end = cols;
                }

                for (r = br; r < br_end; ++r) {
                    for (c = bc; c < bc_end; ++c) {
                        int rr_start = r - 1;
                        int rr_end = r + 1;
                        int cc_start = c - 1;
                        int cc_end = c + 1;
                        int rr, cc;
                        int sum = 0;
                        int count = 0;
                        int idx = r * cols + c;
                        int center = cur[idx];
                        int avg;
                        int bucket;
                        int mixed;

                        if (rr_start < 0) {
                            rr_start = 0;
                        }
                        if (cc_start < 0) {
                            cc_start = 0;
                        }
                        if (rr_end >= rows) {
                            rr_end = rows - 1;
                        }
                        if (cc_end >= cols) {
                            cc_end = cols - 1;
                        }

                        for (rr = rr_start; rr <= rr_end; ++rr) {
                            for (cc = cc_start; cc <= cc_end; ++cc) {
                                sum += cur[rr * cols + cc];
                                ++count;
                            }
                        }

                        avg = sum / count;
                        bucket = avg / 26;
                        if (bucket < 0) {
                            bucket = 0;
                        } else if (bucket > 9) {
                            bucket = 9;
                        }

                        ++bucket_count[bucket];

                        mixed = (center + avg) / 2;
                        if (bucket_count[bucket] > 2 + (pass & 1)) {
                            mixed = (2 * center + avg) / 3;
                        }

                        next[idx] = mixed;
                    }
                }
            }
        }

        {
            int *tmp = cur;
            cur = next;
            next = tmp;
        }
    }

    if (cur != output) {
        for (i = 0; i < rows * cols; ++i) {
            output[i] = cur[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bucketed_matrix_relaxation(const int *input, int *output, int *scratch, int rows, int cols, int nop)
{
    int i;
    int pass;
    int *cur;
    int *next;
    int total;

    if (!input || !output || !scratch || rows <= 0 || cols <= 0) {
        return;
    }

    total = rows * cols;
    for (i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), v, vl);
        i += (int)vl;
    }

    if (nop <= 0) {
        return;
    }

    cur = output;
    next = scratch;

    for (pass = 0; pass < nop; ++pass) {
        int bucket_count[10];
        int br, bc, r, c;

        for (i = 0; i < 10; ++i) {
            bucket_count[i] = 0;
        }

        for (br = 0; br < rows; br += 4) {
            int br_end = br + 4;
            if (br_end > rows) {
                br_end = rows;
            }

            for (bc = 0; bc < cols; bc += 4) {
                int bc_end = bc + 4;
                if (bc_end > cols) {
                    bc_end = cols;
                }

                for (r = br; r < br_end; ++r) {
                    for (c = bc; c < bc_end; ++c) {
                        int rr_start = r - 1;
                        int rr_end = r + 1;
                        int cc_start = c - 1;
                        int cc_end = c + 1;
                        int rr;
                        int sum = 0;
                        int count = 0;
                        int idx = r * cols + c;
                        int center = cur[idx];
                        int avg;
                        int bucket;
                        int mixed;

                        if (rr_start < 0) {
                            rr_start = 0;
                        }
                        if (cc_start < 0) {
                            cc_start = 0;
                        }
                        if (rr_end >= rows) {
                            rr_end = rows - 1;
                        }
                        if (cc_end >= cols) {
                            cc_end = cols - 1;
                        }

                        {
                            int span = cc_end - cc_start + 1;
                            int rr_count = rr_end - rr_start + 1;
                            size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                            for (rr = rr_start; rr <= rr_end; ++rr) {
                                int base = rr * cols + cc_start;
                                vint32m1_t vals =
                                    __riscv_vle32_v_i32m1((const int32_t *)(cur + base), vl);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vals, vl);
                            }

                            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
                            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, zero, vl);
                            sum = (int)__riscv_vmv_x_s_i32m1_i32(red);
                            count = span * rr_count;
                        }

                        avg = sum / count;
                        bucket = avg / 26;
                        if (bucket < 0) {
                            bucket = 0;
                        } else if (bucket > 9) {
                            bucket = 9;
                        }

                        ++bucket_count[bucket];

                        mixed = (center + avg) / 2;
                        if (bucket_count[bucket] > 2 + (pass & 1)) {
                            mixed = (2 * center + avg) / 3;
                        }

                        next[idx] = mixed;
                    }
                }
            }
        }

        {
            int *tmp = cur;
            cur = next;
            next = tmp;
        }
    }

    if (cur != output) {
        for (i = 0; i < total;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(cur + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + i), v, vl);
            i += (int)vl;
        }
    }
}

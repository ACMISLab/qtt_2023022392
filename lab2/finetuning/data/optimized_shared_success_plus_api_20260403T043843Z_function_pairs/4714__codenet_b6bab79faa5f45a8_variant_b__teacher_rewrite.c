/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4714
 * Dataset record id: teacher::codenet_b6bab79faa5f45a8_variant_b::grounded_direct_v1
 * sample_id: codenet_b6bab79faa5f45a8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int tail_active_rows_box3x3_avg(const float *matrix, int rows, int cols,
                                const unsigned char *active, int n, float *out_matrix) {
    if (!matrix || !active || !out_matrix || rows <= 0 || cols <= 0 || n <= 0) {
        return 0;
    }

    int total_active = 0;
    int r = 0;
    while (r < rows) {
        if (active[r]) {
            total_active++;
        }
        r++;
    }

    if (total_active == 0) {
        return 0;
    }

    int skip = total_active > n ? (total_active - n) : 0;
    int seen_active = 0;
    int out_r = 0;
    r = 0;

    while (r < rows) {
        if (active[r]) {
            if (seen_active >= skip) {
                int c = 0;
                while (c < cols) {
                    float sum = 0.0f;
                    int count = 0;

                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += matrix[rr * cols + cc];
                                    count++;
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }

                    out_matrix[out_r * cols + c] = count > 0 ? (sum / (float)count) : 0.0f;
                    c++;
                }
                out_r++;
            }
            seen_active++;
        }
        r++;
    }

    return out_r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tail_active_rows_box3x3_avg(const float *matrix, int rows, int cols, const unsigned char *active, int n, float *out_matrix) {
    if (!matrix || !active || !out_matrix || rows <= 0 || cols <= 0 || n <= 0) {
        return 0;
    }

    int total_active = 0;
    int r = 0;
    while (r < rows) {
        if (active[r]) {
            total_active++;
        }
        r++;
    }

    if (total_active == 0) {
        return 0;
    }

    int skip = total_active > n ? (total_active - n) : 0;
    int seen_active = 0;
    int out_r = 0;
    r = 0;

    while (r < rows) {
        if (active[r]) {
            if (seen_active >= skip) {
                float *out_row = out_matrix + out_r * cols;

                if (cols < 3) {
                    int c = 0;
                    while (c < cols) {
                        float sum = 0.0f;
                        int count = 0;
                        int rr = r - 1;
                        while (rr <= r + 1) {
                            if (rr >= 0 && rr < rows) {
                                int cc = c - 1;
                                while (cc <= c + 1) {
                                    if (cc >= 0 && cc < cols) {
                                        sum += matrix[rr * cols + cc];
                                        count++;
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }
                        out_row[c] = count > 0 ? (sum / (float)count) : 0.0f;
                        c++;
                    }
                } else {
                    {
                        int c = 0;
                        float sum = 0.0f;
                        int count = 0;
                        int rr = r - 1;
                        while (rr <= r + 1) {
                            if (rr >= 0 && rr < rows) {
                                int cc = -1;
                                while (cc <= 1) {
                                    int col = c + cc;
                                    if (col >= 0 && col < cols) {
                                        sum += matrix[rr * cols + col];
                                        count++;
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }
                        out_row[0] = count > 0 ? (sum / (float)count) : 0.0f;
                    }

                    int c = 1;
                    const float inv3 = 1.0f / 3.0f;
                    const float inv6 = 1.0f / 6.0f;
                    const float inv9 = 1.0f / 9.0f;

                    if (r == 0) {
                        const float *rp0 = matrix;
                        if (rows > 1) {
                            const float *rp1 = matrix + cols;
                            while (c < cols - 1) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                                vfloat32m1_t vsum;

                                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(rp0 + c - 1, vl);
                                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(rp0 + c, vl);
                                vfloat32m1_t v2 = __riscv_vle32_v_f32m1(rp0 + c + 1, vl);
                                vsum = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                                vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);

                                v0 = __riscv_vle32_v_f32m1(rp1 + c - 1, vl);
                                v1 = __riscv_vle32_v_f32m1(rp1 + c, vl);
                                v2 = __riscv_vle32_v_f32m1(rp1 + c + 1, vl);
                                vsum = __riscv_vfadd_vv_f32m1(vsum, v0, vl);
                                vsum = __riscv_vfadd_vv_f32m1(vsum, v1, vl);
                                vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);
                                vsum = __riscv_vfmul_vf_f32m1(vsum, inv6, vl);

                                __riscv_vse32_v_f32m1(out_row + c, vsum, vl);
                                c += (int)vl;
                            }
                        } else {
                            while (c < cols - 1) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                                vfloat32m1_t vsum;

                                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(rp0 + c - 1, vl);
                                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(rp0 + c, vl);
                                vfloat32m1_t v2 = __riscv_vle32_v_f32m1(rp0 + c + 1, vl);
                                vsum = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                                vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);
                                vsum = __riscv_vfmul_vf_f32m1(vsum, inv3, vl);

                                __riscv_vse32_v_f32m1(out_row + c, vsum, vl);
                                c += (int)vl;
                            }
                        }
                    } else if (r == rows - 1) {
                        const float *rp0 = matrix + (r - 1) * cols;
                        const float *rp1 = rp0 + cols;
                        while (c < cols - 1) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                            vfloat32m1_t vsum;

                            vfloat32m1_t v0 = __riscv_vle32_v_f32m1(rp0 + c - 1, vl);
                            vfloat32m1_t v1 = __riscv_vle32_v_f32m1(rp0 + c, vl);
                            vfloat32m1_t v2 = __riscv_vle32_v_f32m1(rp0 + c + 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);

                            v0 = __riscv_vle32_v_f32m1(rp1 + c - 1, vl);
                            v1 = __riscv_vle32_v_f32m1(rp1 + c, vl);
                            v2 = __riscv_vle32_v_f32m1(rp1 + c + 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v0, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);
                            vsum = __riscv_vfmul_vf_f32m1(vsum, inv6, vl);

                            __riscv_vse32_v_f32m1(out_row + c, vsum, vl);
                            c += (int)vl;
                        }
                    } else {
                        const float *rp0 = matrix + (r - 1) * cols;
                        const float *rp1 = rp0 + cols;
                        const float *rp2 = rp1 + cols;
                        while (c < cols - 1) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                            vfloat32m1_t vsum;

                            vfloat32m1_t v0 = __riscv_vle32_v_f32m1(rp0 + c - 1, vl);
                            vfloat32m1_t v1 = __riscv_vle32_v_f32m1(rp0 + c, vl);
                            vfloat32m1_t v2 = __riscv_vle32_v_f32m1(rp0 + c + 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);

                            v0 = __riscv_vle32_v_f32m1(rp1 + c - 1, vl);
                            v1 = __riscv_vle32_v_f32m1(rp1 + c, vl);
                            v2 = __riscv_vle32_v_f32m1(rp1 + c + 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v0, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);

                            v0 = __riscv_vle32_v_f32m1(rp2 + c - 1, vl);
                            v1 = __riscv_vle32_v_f32m1(rp2 + c, vl);
                            v2 = __riscv_vle32_v_f32m1(rp2 + c + 1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v0, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v1, vl);
                            vsum = __riscv_vfadd_vv_f32m1(vsum, v2, vl);
                            vsum = __riscv_vfmul_vf_f32m1(vsum, inv9, vl);

                            __riscv_vse32_v_f32m1(out_row + c, vsum, vl);
                            c += (int)vl;
                        }
                    }

                    {
                        int c_last = cols - 1;
                        float sum = 0.0f;
                        int count = 0;
                        int rr = r - 1;
                        while (rr <= r + 1) {
                            if (rr >= 0 && rr < rows) {
                                int cc = -1;
                                while (cc <= 1) {
                                    int col = c_last + cc;
                                    if (col >= 0 && col < cols) {
                                        sum += matrix[rr * cols + col];
                                        count++;
                                    }
                                    cc++;
                                }
                            }
                            rr++;
                        }
                        out_row[c_last] = count > 0 ? (sum / (float)count) : 0.0f;
                    }
                }

                out_r++;
            }
            seen_active++;
        }
        r++;
    }

    return out_r;
}

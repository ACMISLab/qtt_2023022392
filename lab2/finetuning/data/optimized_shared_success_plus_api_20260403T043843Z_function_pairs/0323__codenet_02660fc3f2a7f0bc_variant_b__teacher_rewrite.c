/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0323
 * Dataset record id: teacher::codenet_02660fc3f2a7f0bc_variant_b::grounded_direct_v1
 * sample_id: codenet_02660fc3f2a7f0bc_variant_b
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
int neighborhood_block_accumulate(const float *in, float *out, int rows, int cols, int block_h, int block_w)
{
    if (!in || !out || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int written = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop) {
                int c = bc;
                while (c < c_stop) {
                    float sum = 0.0f;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += in[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    out[r * cols + c] = sum;
                    written++;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_block_accumulate(const float *in, float *out, int rows, int cols, int block_h, int block_w)
{
    if (!in || !out || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int written = 0;
    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_stop = br + block_h;
        if (r_stop > rows) {
            r_stop = rows;
        }

        while (bc < cols) {
            int c_stop = bc + block_w;
            if (c_stop > cols) {
                c_stop = cols;
            }

            int r = br;
            while (r < r_stop) {
                int interior_start = bc;
                if (interior_start < 1) {
                    interior_start = 1;
                }
                int interior_end = c_stop;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }

                int c = bc;

                while (c < interior_start) {
                    float sum = 0.0f;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += in[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    out[r * cols + c] = sum;
                    written++;
                    c++;
                }

                const float *rowm1_base = (r > 0) ? (in + (r - 1) * cols) : 0;
                const float *row0_base = in + r * cols;
                const float *rowp1_base = (r + 1 < rows) ? (in + (r + 1) * cols) : 0;
                float *out_row = out + r * cols;

                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    const float *row0 = row0_base + c;
                    vfloat32m1_t r0l = __riscv_vle32_v_f32m1(row0 - 1, vl);
                    vfloat32m1_t r0m = __riscv_vle32_v_f32m1(row0, vl);
                    vfloat32m1_t r0r = __riscv_vle32_v_f32m1(row0 + 1, vl);

                    vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(r0l, r0m, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, r0r, vl);

                    if (rowm1_base) {
                        const float *rowm1 = rowm1_base + c;
                        vfloat32m1_t rm1l = __riscv_vle32_v_f32m1(rowm1 - 1, vl);
                        vfloat32m1_t rm1m = __riscv_vle32_v_f32m1(rowm1, vl);
                        vfloat32m1_t rm1r = __riscv_vle32_v_f32m1(rowm1 + 1, vl);

                        vfloat32m1_t s0 = __riscv_vfadd_vv_f32m1(rm1l, rm1m, vl);
                        s0 = __riscv_vfadd_vv_f32m1(s0, rm1r, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, s0, vl);
                    }

                    if (rowp1_base) {
                        const float *rowp1 = rowp1_base + c;
                        vfloat32m1_t rp1l = __riscv_vle32_v_f32m1(rowp1 - 1, vl);
                        vfloat32m1_t rp1m = __riscv_vle32_v_f32m1(rowp1, vl);
                        vfloat32m1_t rp1r = __riscv_vle32_v_f32m1(rowp1 + 1, vl);

                        vfloat32m1_t s2 = __riscv_vfadd_vv_f32m1(rp1l, rp1m, vl);
                        s2 = __riscv_vfadd_vv_f32m1(s2, rp1r, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, s2, vl);
                    }

                    __riscv_vse32_v_f32m1(out_row + c, vsum, vl);

                    c += (int)vl;
                    written += (int)vl;
                }

                while (c < c_stop) {
                    float sum = 0.0f;
                    int rr = r - 1;
                    while (rr <= r + 1) {
                        if (rr >= 0 && rr < rows) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (cc >= 0 && cc < cols) {
                                    sum += in[rr * cols + cc];
                                }
                                cc++;
                            }
                        }
                        rr++;
                    }
                    out[r * cols + c] = sum;
                    written++;
                    c++;
                }

                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return written;
}

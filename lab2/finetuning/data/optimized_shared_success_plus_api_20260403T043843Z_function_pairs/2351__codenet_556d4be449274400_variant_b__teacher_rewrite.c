/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2351
 * Dataset record id: teacher::codenet_556d4be449274400_variant_b::grounded_direct_v1
 * sample_id: codenet_556d4be449274400_variant_b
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
void block_neighborhood_rank(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    int br;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + block_w;
            int r = br;
            if (c_end > cols) {
                c_end = cols;
            }

            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int rr = r - 1;
                    int sum = 0;
                    int cnt = 0;

                    while (rr <= r + 1) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                sum += src[rr * cols + cc];
                                cnt += 1;
                            }
                            cc += 1;
                        }
                        rr += 1;
                    }

                    dst[r * cols + c] = sum / cnt;
                    c += 1;
                }
                r += 1;
            }

            bc = c_end;
        }

        br = r_end;
    }

    br = 0;
    while (br < rows) {
        int base = br * cols;
        int j = 1;

        while (j < cols) {
            int key = dst[base + j];
            int left = 0;
            int right = j - 1;

            while (left <= right) {
                int mid = left + ((right - left) >> 1);
                if (dst[base + mid] <= key) {
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }

            {
                int insert_at = left;
                int k = j - 1;
                while (k >= insert_at) {
                    dst[base + k + 1] = dst[base + k];
                    k -= 1;
                }
                dst[base + insert_at] = key;
            }

            j += 1;
        }

        br += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_rank(const int *src, int rows, int cols, int block_h, int block_w, int *dst)
{
    int br;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    br = 0;
    while (br < rows) {
        int bc = 0;
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        while (bc < cols) {
            int c_end = bc + block_w;
            int r = br;
            if (c_end > cols) {
                c_end = cols;
            }

            while (r < r_end) {
                if (r > 0 && r + 1 < rows) {
                    int c = bc;
                    int interior_start = c < 1 ? 1 : c;
                    int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;
                    int base = r * cols;

                    while (c < interior_start) {
                        int rr = r - 1;
                        int sum = 0;
                        int cnt = 0;
                        while (rr <= r + 1) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                    sum += src[rr * cols + cc];
                                    cnt += 1;
                                }
                                cc += 1;
                            }
                            rr += 1;
                        }
                        dst[base + c] = sum / cnt;
                        c += 1;
                    }

                    c = interior_start;
                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                        int up = (r - 1) * cols + c;
                        int mid = r * cols + c;
                        int dn = (r + 1) * cols + c;

                        vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + up - 1), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + up), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + up + 1), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + mid - 1), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + mid), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + mid + 1), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + dn - 1), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + dn), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);
                        v = __riscv_vle32_v_i32m1((const int32_t *)(src + dn + 1), vl);
                        sum = __riscv_vadd_vv_i32m1(sum, v, vl);

                        sum = __riscv_vdiv_vx_i32m1(sum, 9, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst + mid), sum, vl);

                        c += (int)vl;
                    }

                    while (c < c_end) {
                        int rr = r - 1;
                        int sum = 0;
                        int cnt = 0;
                        while (rr <= r + 1) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                    sum += src[rr * cols + cc];
                                    cnt += 1;
                                }
                                cc += 1;
                            }
                            rr += 1;
                        }
                        dst[base + c] = sum / cnt;
                        c += 1;
                    }
                } else {
                    int c = bc;
                    int base = r * cols;
                    while (c < c_end) {
                        int rr = r - 1;
                        int sum = 0;
                        int cnt = 0;
                        while (rr <= r + 1) {
                            int cc = c - 1;
                            while (cc <= c + 1) {
                                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                                    sum += src[rr * cols + cc];
                                    cnt += 1;
                                }
                                cc += 1;
                            }
                            rr += 1;
                        }
                        dst[base + c] = sum / cnt;
                        c += 1;
                    }
                }
                r += 1;
            }

            bc = c_end;
        }

        br = r_end;
    }

    br = 0;
    while (br < rows) {
        int base = br * cols;
        int j = 1;

        while (j < cols) {
            int key = dst[base + j];
            int left = 0;
            int right = j - 1;

            while (left <= right) {
                int mid = left + ((right - left) >> 1);
                if (dst[base + mid] <= key) {
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }

            {
                int insert_at = left;
                int k = j - 1;
                while (k >= insert_at) {
                    dst[base + k + 1] = dst[base + k];
                    k -= 1;
                }
                dst[base + insert_at] = key;
            }

            j += 1;
        }

        br += 1;
    }
}

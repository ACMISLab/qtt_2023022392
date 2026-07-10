/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5172
 * Dataset record id: teacher::codenet_cca0969e6d540e55_variant_b::grounded_direct_v1
 * sample_id: codenet_cca0969e6d540e55_variant_b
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
int encode_neighborhood_sums_base(const int *matrix, int rows, int cols, int base, char *out, int out_capacity) {
    if (!matrix || !out || rows <= 0 || cols <= 0 || base < 2 || base > 16 || out_capacity <= 0) {
        return -1;
    }

    const char digits[] = "0123456789abcdef";
    int r = 0;
    int pos = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        acc += matrix[rr * cols + cc];
                    }
                    cc++;
                }
                rr++;
            }

            if (acc < 0) {
                if (pos >= out_capacity - 1) {
                    return -1;
                }
                out[pos++] = '-';
            }

            unsigned long value = (acc < 0) ? (unsigned long)(-(acc + 1)) + 1UL : (unsigned long)acc;
            char rev[32];
            int len = 0;

            do {
                unsigned long q = value / (unsigned long)base;
                unsigned long rem = value - q * (unsigned long)base;
                rev[len++] = digits[rem];
                value = q;
            } while (value != 0);

            while (len > 0) {
                if (pos >= out_capacity - 1) {
                    return -1;
                }
                out[pos++] = rev[--len];
            }

            if (c + 1 < cols) {
                if (pos >= out_capacity - 1) {
                    return -1;
                }
                out[pos++] = ' ';
            }
            c++;
        }

        if (r + 1 < rows) {
            if (pos >= out_capacity - 1) {
                return -1;
            }
            out[pos++] = '\n';
        }
        r++;
    }

    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode_neighborhood_sums_base(const int *matrix, int rows, int cols, int base, char *out, int out_capacity)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || base < 2 || base > 16 || out_capacity <= 0) {
        return -1;
    }

    const char digits[] = "0123456789abcdef";
    int pos = 0;
    int r = 0;

    while (r < rows) {
        if (r > 0 && r + 1 < rows && cols > 2) {
            int c0 = 0;
            long acc0 = 0;
            int rr0 = r - 1;
            while (rr0 <= r + 1) {
                int cc0 = c0 - 1;
                while (cc0 <= c0 + 1) {
                    if (rr0 >= 0 && rr0 < rows && cc0 >= 0 && cc0 < cols) {
                        acc0 += matrix[rr0 * cols + cc0];
                    }
                    cc0++;
                }
                rr0++;
            }

            {
                if (acc0 < 0) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = '-';
                }

                unsigned long value = (acc0 < 0) ? (unsigned long)(-(acc0 + 1)) + 1UL : (unsigned long)acc0;
                char rev[32];
                int len = 0;

                do {
                    unsigned long q = value / (unsigned long)base;
                    unsigned long rem = value - q * (unsigned long)base;
                    rev[len++] = digits[rem];
                    value = q;
                } while (value != 0);

                while (len > 0) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = rev[--len];
                }

                if (c0 + 1 < cols) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = ' ';
                }
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                const int *row_up = matrix + (r - 1) * cols + c;
                const int *row_mid = matrix + r * cols + c;
                const int *row_dn = matrix + (r + 1) * cols + c;

                vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up - 1, vl);
                vint32m1_t up_m = __riscv_vle32_v_i32m1(row_up, vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up + 1, vl);
                vint32m1_t md_l = __riscv_vle32_v_i32m1(row_mid - 1, vl);
                vint32m1_t md_m = __riscv_vle32_v_i32m1(row_mid, vl);
                vint32m1_t md_r = __riscv_vle32_v_i32m1(row_mid + 1, vl);
                vint32m1_t dn_l = __riscv_vle32_v_i32m1(row_dn - 1, vl);
                vint32m1_t dn_m = __riscv_vle32_v_i32m1(row_dn, vl);
                vint32m1_t dn_r = __riscv_vle32_v_i32m1(row_dn + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, md_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, md_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, md_r, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_l, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_m, vl);
                sum = __riscv_vadd_vv_i32m1(sum, dn_r, vl);

                vint32m1_t sum_work = sum;
                for (size_t i = 0; i < vl; ++i) {
                    long acc = (long)__riscv_vmv_x_s_i32m1_i32(sum_work);
                    int col = c + (int)i;

                    if (acc < 0) {
                        if (pos >= out_capacity - 1) {
                            return -1;
                        }
                        out[pos++] = '-';
                    }

                    unsigned long value = (acc < 0) ? (unsigned long)(-(acc + 1)) + 1UL : (unsigned long)acc;
                    char rev[32];
                    int len = 0;

                    do {
                        unsigned long q = value / (unsigned long)base;
                        unsigned long rem = value - q * (unsigned long)base;
                        rev[len++] = digits[rem];
                        value = q;
                    } while (value != 0);

                    while (len > 0) {
                        if (pos >= out_capacity - 1) {
                            return -1;
                        }
                        out[pos++] = rev[--len];
                    }

                    if (col + 1 < cols) {
                        if (pos >= out_capacity - 1) {
                            return -1;
                        }
                        out[pos++] = ' ';
                    }

                    sum_work = __riscv_vslidedown_vx_i32m1(sum_work, 1, vl);
                }

                c += (int)vl;
            }

            int c1 = cols - 1;
            long acc1 = 0;
            int rr1 = r - 1;
            while (rr1 <= r + 1) {
                int cc1 = c1 - 1;
                while (cc1 <= c1 + 1) {
                    if (rr1 >= 0 && rr1 < rows && cc1 >= 0 && cc1 < cols) {
                        acc1 += matrix[rr1 * cols + cc1];
                    }
                    cc1++;
                }
                rr1++;
            }

            {
                if (acc1 < 0) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = '-';
                }

                unsigned long value = (acc1 < 0) ? (unsigned long)(-(acc1 + 1)) + 1UL : (unsigned long)acc1;
                char rev[32];
                int len = 0;

                do {
                    unsigned long q = value / (unsigned long)base;
                    unsigned long rem = value - q * (unsigned long)base;
                    rev[len++] = digits[rem];
                    value = q;
                } while (value != 0);

                while (len > 0) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = rev[--len];
                }

                if (c1 + 1 < cols) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = ' ';
                }
            }
        } else {
            int c = 0;
            while (c < cols) {
                long acc = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            acc += matrix[rr * cols + cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                if (acc < 0) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = '-';
                }

                unsigned long value = (acc < 0) ? (unsigned long)(-(acc + 1)) + 1UL : (unsigned long)acc;
                char rev[32];
                int len = 0;

                do {
                    unsigned long q = value / (unsigned long)base;
                    unsigned long rem = value - q * (unsigned long)base;
                    rev[len++] = digits[rem];
                    value = q;
                } while (value != 0);

                while (len > 0) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = rev[--len];
                }

                if (c + 1 < cols) {
                    if (pos >= out_capacity - 1) {
                        return -1;
                    }
                    out[pos++] = ' ';
                }
                c++;
            }
        }

        if (r + 1 < rows) {
            if (pos >= out_capacity - 1) {
                return -1;
            }
            out[pos++] = '\n';
        }
        r++;
    }

    out[pos] = '\0';
    return pos;
}

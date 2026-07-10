/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6684
 * Dataset record id: teacher::codenet_25387285eed8a3df_variant_b::grounded_direct_v1
 * sample_id: codenet_25387285eed8a3df_variant_b
 * split: val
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
int neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int r = 0;
    int written = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        sum += src[rr * stride + cc];
                    }
                    cc++;
                }
                rr++;
            }

            int m = sum < 0 ? -sum : sum;
            int n = src[r * stride + c];
            if (n < 0) {
                n = -n;
            }

            if (m == 0 || n == 0) {
                dst[r * stride + c] = m + n;
            } else {
                while (1) {
                    if (m > n) {
                        m %= n;
                        if (m == 0) {
                            dst[r * stride + c] = n;
                            break;
                        }
                    } else {
                        n %= m;
                        if (n == 0) {
                            dst[r * stride + c] = m;
                            break;
                        }
                    }
                }
            }

            written++;
            c++;
        }
        r++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_filter(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int written = 0;
    int use_vector = (src != dst && rows > 2 && cols > 2);

    int r = 0;
    while (r < rows) {
        if (!use_vector || r == 0 || r == rows - 1) {
            int c = 0;
            while (c < cols) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                int m = sum < 0 ? -sum : sum;
                int n = src[r * stride + c];
                if (n < 0) {
                    n = -n;
                }

                if (m == 0 || n == 0) {
                    dst[r * stride + c] = m + n;
                } else {
                    while (1) {
                        if (m > n) {
                            m %= n;
                            if (m == 0) {
                                dst[r * stride + c] = n;
                                break;
                            }
                        } else {
                            n %= m;
                            if (n == 0) {
                                dst[r * stride + c] = m;
                                break;
                            }
                        }
                    }
                }

                written++;
                c++;
            }
        } else {
            int c = 0;
            {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                int m = sum < 0 ? -sum : sum;
                int n = src[r * stride + c];
                if (n < 0) {
                    n = -n;
                }

                if (m == 0 || n == 0) {
                    dst[r * stride + c] = m + n;
                } else {
                    while (1) {
                        if (m > n) {
                            m %= n;
                            if (m == 0) {
                                dst[r * stride + c] = n;
                                break;
                            }
                        } else {
                            n %= m;
                            if (n == 0) {
                                dst[r * stride + c] = m;
                                break;
                            }
                        }
                    }
                }
                written++;
            }

            c = 1;
            {
                const int *top = src + (r - 1) * stride;
                const int *mid = src + r * stride;
                const int *bot = src + (r + 1) * stride;
                int *out = dst + r * stride;
                int interior_end = cols - 2;

                while (c <= interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));

                    vint32m1_t t0 = __riscv_vle32_v_i32m1(top + c - 1, vl);
                    vint32m1_t t1 = __riscv_vle32_v_i32m1(top + c, vl);
                    vint32m1_t t2 = __riscv_vle32_v_i32m1(top + c + 1, vl);

                    vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + c - 1, vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + c, vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + c + 1, vl);

                    vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + c - 1, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + c, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + c + 1, vl);

                    vint32m1_t sumv = __riscv_vadd_vv_i32m1(t0, t1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, t2, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, m0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, m1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, m2, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);

                    vint32m1_t sum_tmp = sumv;
                    vint32m1_t n_tmp = m1;
                    for (size_t lane = 0; lane < vl; ++lane) {
                        int m = __riscv_vmv_x_s_i32m1_i32(sum_tmp);
                        int n = __riscv_vmv_x_s_i32m1_i32(n_tmp);
                        sum_tmp = __riscv_vslidedown_vx_i32m1(sum_tmp, 1, vl);
                        n_tmp = __riscv_vslidedown_vx_i32m1(n_tmp, 1, vl);

                        if (m < 0) {
                            m = -m;
                        }
                        if (n < 0) {
                            n = -n;
                        }

                        if (m == 0 || n == 0) {
                            out[c + (int)lane] = m + n;
                        } else {
                            while (1) {
                                if (m > n) {
                                    m %= n;
                                    if (m == 0) {
                                        out[c + (int)lane] = n;
                                        break;
                                    }
                                } else {
                                    n %= m;
                                    if (n == 0) {
                                        out[c + (int)lane] = m;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    written += (int)vl;
                    c += (int)vl;
                }
            }

            c = cols - 1;
            {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += src[rr * stride + cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                int m = sum < 0 ? -sum : sum;
                int n = src[r * stride + c];
                if (n < 0) {
                    n = -n;
                }

                if (m == 0 || n == 0) {
                    dst[r * stride + c] = m + n;
                } else {
                    while (1) {
                        if (m > n) {
                            m %= n;
                            if (m == 0) {
                                dst[r * stride + c] = n;
                                break;
                            }
                        } else {
                            n %= m;
                            if (n == 0) {
                                dst[r * stride + c] = m;
                                break;
                            }
                        }
                    }
                }
                written++;
            }
        }

        r++;
    }

    return written;
}

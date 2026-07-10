/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1192
 * Dataset record id: teacher::codenet_2a9aa237370616e2_variant_a::grounded_direct_v1
 * sample_id: codenet_2a9aa237370616e2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int stride_bucket_reduce(const int *data, int n, int stride, int seed_c, int *reduced)
{
    if (data == 0 || reduced == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int c = seed_c;
    int total = 0;

    for (int depth = 0; depth < 5; ++depth) {
        int local = 0;
        int i = 0;
        while (i < 10) {
            int idx = (depth + i * stride) % n;
            int v = data[idx];

            if (depth < 3 && c >= (i + depth) / 2) {
                local += v - i;
                c -= (v & 1);
            } else if (depth == 3 && c < 10) {
                if (v > c) {
                    local += c;
                } else {
                    local += v;
                }
                c += (v & 3) - 1;
            } else {
                local += v / (depth + 1);
            }

            ++i;
        }

        total += local;
        if (c < 0) {
            c = 0;
        } else if (c > 63) {
            c = 63;
        }
    }

    *reduced = total;
    return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_bucket_reduce(const int *data, int n, int stride, int seed_c, int *reduced)
{
    if (data == 0 || reduced == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int c = seed_c;
    int total = 0;
    int stride_mod = stride % n;

    for (int depth = 0; depth < 5; ++depth) {
        int local = 0;
        int i = 0;
        int idx = depth % n;

        if (depth < 3) {
            for (; i < 10; ++i) {
                if (c < (i + depth) / 2) {
                    break;
                }
                int v = data[idx];
                local += v - i;
                c -= (v & 1);
                idx += stride_mod;
                if (idx >= n) {
                    idx -= n;
                }
            }

            int rem = 10 - i;
            if (rem) {
                int divisor = depth + 1;
                ptrdiff_t byte_stride = (ptrdiff_t)stride_mod * (ptrdiff_t)sizeof(int);
                size_t remaining = (size_t)rem;
                size_t vlmax = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int idx_cur = idx;

                if (stride_mod == 0) {
                    vint32m1_t v = __riscv_vmv_v_x_i32m1(data[idx_cur], vlmax);
                    if (divisor != 1) {
                        v = __riscv_vdiv_vx_i32m1(v, divisor, vlmax);
                    }
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                } else {
                    while (remaining) {
                        int max_no_wrap = ((n - 1 - idx_cur) / stride_mod) + 1;
                        size_t len = remaining;
                        if ((int)len > max_no_wrap) {
                            len = (size_t)max_no_wrap;
                        }

                        size_t vl = __riscv_vsetvl_e32m1(len);
                        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(data + idx_cur), byte_stride, vl);
                        if (divisor != 1) {
                            v = __riscv_vdiv_vx_i32m1(v, divisor, vl);
                        }
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

                        remaining -= len;
                        idx_cur += (int)(len * (size_t)stride_mod);
                        if (idx_cur >= n) {
                            idx_cur -= n;
                        }
                    }
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t tmp[1];
                __riscv_vse32_v_i32m1(tmp, vred, 1);
                local += (int)tmp[0];
            }
        } else if (depth == 3) {
            for (; i < 10 && c < 10; ++i) {
                int v = data[idx];
                local += (v > c) ? c : v;
                c += (v & 3) - 1;
                idx += stride_mod;
                if (idx >= n) {
                    idx -= n;
                }
            }

            int rem = 10 - i;
            if (rem) {
                int divisor = 4;
                ptrdiff_t byte_stride = (ptrdiff_t)stride_mod * (ptrdiff_t)sizeof(int);
                size_t remaining = (size_t)rem;
                size_t vlmax = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int idx_cur = idx;

                if (stride_mod == 0) {
                    vint32m1_t v = __riscv_vmv_v_x_i32m1(data[idx_cur], vlmax);
                    v = __riscv_vdiv_vx_i32m1(v, divisor, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                } else {
                    while (remaining) {
                        int max_no_wrap = ((n - 1 - idx_cur) / stride_mod) + 1;
                        size_t len = remaining;
                        if ((int)len > max_no_wrap) {
                            len = (size_t)max_no_wrap;
                        }

                        size_t vl = __riscv_vsetvl_e32m1(len);
                        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(data + idx_cur), byte_stride, vl);
                        v = __riscv_vdiv_vx_i32m1(v, divisor, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

                        remaining -= len;
                        idx_cur += (int)(len * (size_t)stride_mod);
                        if (idx_cur >= n) {
                            idx_cur -= n;
                        }
                    }
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t tmp[1];
                __riscv_vse32_v_i32m1(tmp, vred, 1);
                local += (int)tmp[0];
            }
        } else {
            int divisor = 5;
            ptrdiff_t byte_stride = (ptrdiff_t)stride_mod * (ptrdiff_t)sizeof(int);
            size_t remaining = 10;
            size_t vlmax = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            int idx_cur = idx;

            if (stride_mod == 0) {
                vint32m1_t v = __riscv_vmv_v_x_i32m1(data[idx_cur], vlmax);
                v = __riscv_vdiv_vx_i32m1(v, divisor, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            } else {
                while (remaining) {
                    int max_no_wrap = ((n - 1 - idx_cur) / stride_mod) + 1;
                    size_t len = remaining;
                    if ((int)len > max_no_wrap) {
                        len = (size_t)max_no_wrap;
                    }

                    size_t vl = __riscv_vsetvl_e32m1(len);
                    vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(data + idx_cur), byte_stride, vl);
                    v = __riscv_vdiv_vx_i32m1(v, divisor, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

                    remaining -= len;
                    idx_cur += (int)(len * (size_t)stride_mod);
                    if (idx_cur >= n) {
                        idx_cur -= n;
                    }
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t tmp[1];
            __riscv_vse32_v_i32m1(tmp, vred, 1);
            local += (int)tmp[0];
        }

        total += local;
        if (c < 0) {
            c = 0;
        } else if (c > 63) {
            c = 63;
        }
    }

    *reduced = total;
    return c;
}

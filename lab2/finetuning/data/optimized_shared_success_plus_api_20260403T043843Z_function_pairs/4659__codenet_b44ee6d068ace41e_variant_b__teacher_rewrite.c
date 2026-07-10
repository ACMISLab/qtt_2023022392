/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4659
 * Dataset record id: teacher::codenet_b44ee6d068ace41e_variant_b::grounded_direct_v1
 * sample_id: codenet_b44ee6d068ace41e_variant_b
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
void prime_stride_neighborhood_sum(const int *src, int rows, int cols, int max_stride, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (max_stride < 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                dst[r * cols + c] = src[r * cols + c];
            }
        }
        return;
    }

    int is_prime[max_stride + 1];
    for (int i = 0; i <= max_stride; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i * i <= max_stride; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            while (j <= max_stride) {
                is_prime[j] = 0;
                j += i;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = src[r * cols + c];
            for (int d = 2; d <= max_stride; ++d) {
                if (!is_prime[d]) {
                    continue;
                }

                int rr = r - d;
                if (rr >= 0) {
                    acc += src[rr * cols + c];
                }
                rr = r + d;
                if (rr < rows) {
                    acc += src[rr * cols + c];
                }

                int cc = c - d;
                if (cc >= 0) {
                    acc += src[r * cols + cc];
                }
                cc = c + d;
                if (cc < cols) {
                    acc += src[r * cols + cc];
                }
            }
            dst[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_stride_neighborhood_sum(const int *src, int rows, int cols, int max_stride, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (max_stride < 2) {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), v, vl);
                c += (int)vl;
            }
        }
        return;
    }

    int is_prime[max_stride + 1];
    size_t plen = (size_t)max_stride + 1;
    size_t pvlmax = __riscv_vsetvl_e32m1(plen);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, pvlmax);
    for (size_t i = 0; i < plen; ) {
        size_t vl = __riscv_vsetvl_e32m1(plen - i);
        __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), vone, vl);
        i += vl;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i * i <= max_stride; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            while (j <= max_stride) {
                is_prime[j] = 0;
                j += i;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;

        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c0), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + base + c0), vsrc, vl);
            c0 += (int)vl;
        }

        for (int d = 2; d <= max_stride; ++d) {
            if (!is_prime[d]) {
                continue;
            }

            int rr = r - d;
            if (rr >= 0) {
                int src_base = rr * cols;
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(dst + base + c), vl);
                    vint32m1_t vnei = __riscv_vle32_v_i32m1((const int32_t *)(src + src_base + c), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vnei, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), vacc, vl);
                    c += (int)vl;
                }
            }

            rr = r + d;
            if (rr < rows) {
                int src_base = rr * cols;
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(dst + base + c), vl);
                    vint32m1_t vnei = __riscv_vle32_v_i32m1((const int32_t *)(src + src_base + c), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vnei, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), vacc, vl);
                    c += (int)vl;
                }
            }

            int n = cols - d;
            if (n > 0) {
                int off = 0;
                while (off < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - off));
                    vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(dst + base + d + off), vl);
                    vint32m1_t vnei = __riscv_vle32_v_i32m1((const int32_t *)(src + base + off), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vnei, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + base + d + off), vacc, vl);
                    off += (int)vl;
                }

                off = 0;
                while (off < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - off));
                    vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(dst + base + off), vl);
                    vint32m1_t vnei = __riscv_vle32_v_i32m1((const int32_t *)(src + base + d + off), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vnei, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + base + off), vacc, vl);
                    off += (int)vl;
                }
            }
        }
    }
}

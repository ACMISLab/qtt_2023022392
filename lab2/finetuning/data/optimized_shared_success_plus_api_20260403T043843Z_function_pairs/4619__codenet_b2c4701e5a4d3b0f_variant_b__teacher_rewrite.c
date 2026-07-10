/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4619
 * Dataset record id: teacher::codenet_b2c4701e5a4d3b0f_variant_b::grounded_direct_v1
 * sample_id: codenet_b2c4701e5a4d3b0f_variant_b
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
int diffuse_rounded_growth(const int *input, int *output, int *workspace, int rows, int cols, int iterations)
{
    if (input == 0 || output == 0 || workspace == 0 || rows <= 0 || cols <= 0 || iterations < 0) {
        return -1;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        output[i] = input[i];
    }

    int *curr = output;
    int *next = workspace;

    for (int step = 0; step < iterations; ++step) {
        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                long long acc = (long long)curr[idx] * 4;
                int weight = 4;

                if (r > 0) {
                    acc += (long long)curr[idx - cols] * 2;
                    weight += 2;
                }
                if (r + 1 < rows) {
                    acc += (long long)curr[idx + cols] * 2;
                    weight += 2;
                }
                if (c > 0) {
                    acc += (long long)curr[idx - 1] * 2;
                    weight += 2;
                }
                if (c + 1 < cols) {
                    acc += (long long)curr[idx + 1] * 2;
                    weight += 2;
                }

                long long blended = acc / weight;
                long long grown = (blended * 105 + 99) / 100;
                long long rem = grown % 1000;
                if (rem != 0) {
                    grown += 1000 - rem;
                }

                if (grown > 2147483647LL) {
                    grown = 2147483647LL;
                } else if (grown < -2147483647LL - 1LL) {
                    grown = -2147483647LL - 1LL;
                }

                next[idx] = (int)grown;
            }
        }

        int *tmp = curr;
        curr = next;
        next = tmp;
    }

    if (curr != output) {
        for (int i = 0; i < total; ++i) {
            output[i] = curr[i];
        }
    }

    int checksum = 0;
    for (int i = 0; i < total; ++i) {
        checksum ^= output[i] + i * 131;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int diffuse_rounded_growth(const int *input, int *output, int *workspace, int rows, int cols, int iterations)
{
    if (input == 0 || output == 0 || workspace == 0 || rows <= 0 || cols <= 0 || iterations < 0) {
        return -1;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), v, vl);
        i += (int)vl;
    }

    int *curr = output;
    int *next = workspace;

    for (int step = 0; step < iterations; ++step) {
        for (int r = 0; r < rows; ++r) {
            const int row_base = r * cols;
            const int has_up = (r > 0);
            const int has_dn = (r + 1 < rows);

            {
                const int c = 0;
                const int idx = row_base + c;
                long long acc = (long long)curr[idx] * 4LL;
                int weight = 4;
                if (has_up) {
                    acc += (long long)curr[idx - cols] * 2LL;
                    weight += 2;
                }
                if (has_dn) {
                    acc += (long long)curr[idx + cols] * 2LL;
                    weight += 2;
                }
                if (c + 1 < cols) {
                    acc += (long long)curr[idx + 1] * 2LL;
                    weight += 2;
                }

                long long blended = acc / (long long)weight;
                long long grown = (blended * 105LL + 99LL) / 100LL;
                long long rem = grown % 1000LL;
                if (rem != 0) {
                    grown += 1000LL - rem;
                }
                if (grown > 2147483647LL) {
                    grown = 2147483647LL;
                } else if (grown < (-2147483647LL - 1LL)) {
                    grown = (-2147483647LL - 1LL);
                }
                next[idx] = (int)grown;
            }

            if (cols > 2) {
                int c = 1;
                const int c_end = cols - 1;
                int base_weight = 8;
                if (has_up) base_weight += 2;
                if (has_dn) base_weight += 2;

                while (c < c_end) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    const int *p = curr + row_base + c;
                    const vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
                    const vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(p - 1), vl);
                    const vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(p + 1), vl);

                    vint64m2_t acc64 = __riscv_vwadd_vx_i64m2(vc, 0, vl);
                    acc64 = __riscv_vmul_vx_i64m2(acc64, 4LL, vl);

                    vint64m2_t l64 = __riscv_vwadd_vx_i64m2(vlft, 0, vl);
                    vint64m2_t r64 = __riscv_vwadd_vx_i64m2(vrgt, 0, vl);
                    vint64m2_t lr = __riscv_vadd_vv_i64m2(l64, r64, vl);
                    lr = __riscv_vmul_vx_i64m2(lr, 2LL, vl);
                    acc64 = __riscv_vadd_vv_i64m2(acc64, lr, vl);

                    if (has_up) {
                        const vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(p - cols), vl);
                        vint64m2_t up64 = __riscv_vwadd_vx_i64m2(vup, 0, vl);
                        up64 = __riscv_vmul_vx_i64m2(up64, 2LL, vl);
                        acc64 = __riscv_vadd_vv_i64m2(acc64, up64, vl);
                    }
                    if (has_dn) {
                        const vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(p + cols), vl);
                        vint64m2_t dn64 = __riscv_vwadd_vx_i64m2(vdn, 0, vl);
                        dn64 = __riscv_vmul_vx_i64m2(dn64, 2LL, vl);
                        acc64 = __riscv_vadd_vv_i64m2(acc64, dn64, vl);
                    }

                    vint64m2_t blended = __riscv_vdiv_vx_i64m2(acc64, (long long)base_weight, vl);
                    blended = __riscv_vmul_vx_i64m2(blended, 105LL, vl);
                    blended = __riscv_vadd_vx_i64m2(blended, 99LL, vl);
                    vint64m2_t grown = __riscv_vdiv_vx_i64m2(blended, 100LL, vl);

                    const vint64m2_t grem = __riscv_vrem_vx_i64m2(grown, 1000LL, vl);
                    const vbool32_t m_rem = __riscv_vmsne_vx_i64m2_b32(grem, 0LL, vl);
                    const vint64m2_t gadd = __riscv_vrsub_vx_i64m2(grem, 1000LL, vl);
                    grown = __riscv_vadd_vv_i64m2_m(m_rem, grown, gadd, vl);

                    grown = __riscv_vmin_vx_i64m2(grown, 2147483647LL, vl);
                    grown = __riscv_vmax_vx_i64m2(grown, (-2147483647LL - 1LL), vl);

                    const vint32m1_t out32 = __riscv_vncvt_x_x_w_i32m1(grown, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(next + row_base + c), out32, vl);

                    c += (int)vl;
                }
            }

            {
                const int c = cols - 1;
                const int idx = row_base + c;
                if (c >= 1) {
                    long long acc = (long long)curr[idx] * 4LL;
                    int weight = 4;
                    if (has_up) {
                        acc += (long long)curr[idx - cols] * 2LL;
                        weight += 2;
                    }
                    if (has_dn) {
                        acc += (long long)curr[idx + cols] * 2LL;
                        weight += 2;
                    }
                    if (c > 0) {
                        acc += (long long)curr[idx - 1] * 2LL;
                        weight += 2;
                    }

                    long long blended = acc / (long long)weight;
                    long long grown = (blended * 105LL + 99LL) / 100LL;
                    long long rem = grown % 1000LL;
                    if (rem != 0) {
                        grown += 1000LL - rem;
                    }
                    if (grown > 2147483647LL) {
                        grown = 2147483647LL;
                    } else if (grown < (-2147483647LL - 1LL)) {
                        grown = (-2147483647LL - 1LL);
                    }
                    next[idx] = (int)grown;
                }
            }
        }

        {
            int *tmp = curr;
            curr = next;
            next = tmp;
        }
    }

    if (curr != output) {
        for (int i = 0; i < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(curr + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + i), v, vl);
            i += (int)vl;
        }
    }

    int checksum = 0;
    for (int i = 0; i < total; ++i) {
        checksum ^= output[i] + i * 131;
    }

    return checksum;
}

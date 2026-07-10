/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4920
 * Dataset record id: teacher::codenet_c090a82440fc8bbd_variant_b::grounded_direct_v1
 * sample_id: codenet_c090a82440fc8bbd_variant_b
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
void compute_divisor_neighborhood_map(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    long long v = input[rr * in_stride + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v == 0) {
                        continue;
                    }

                    int divisor_count = 0;
                    for (long long k = 1; k * k <= v; ++k) {
                        if (v % k == 0) {
                            divisor_count += (k * k == v) ? 1 : 2;
                        }
                    }
                    sum += divisor_count;
                }
            }
            output[r * out_stride + c] = (int)sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_divisor_neighborhood_map(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int zero_row[cols];
    int buf0[cols];
    int buf1[cols];
    int buf2[cols];

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(zero_row + c), z, vl);
            c += (int)vl;
        }
    }

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(input + c), vl);

            vint32m1_t v_sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
            vuint32m1_t sign_u = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
            vuint32m1_t vx_u = __riscv_vreinterpret_v_i32m1_u32m1(vx);
            vuint32m1_t vabs = __riscv_vxor_vv_u32m1(vx_u, sign_u, vl);
            vabs = __riscv_vsub_vv_u32m1(vabs, sign_u, vl);

            uint32_t abs_buf[vl];
            __riscv_vse32_v_u32m1(abs_buf, vabs, vl);
            uint32_t maxv = 0;
            for (size_t j = 0; j < vl; ++j) {
                uint32_t v = abs_buf[j];
                if (v > maxv) maxv = v;
            }

            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            if (maxv > 0) {
                for (uint32_t k = 1; k <= maxv / k; ++k) {
                    uint32_t kk = k * k;
                    vbool32_t active = __riscv_vmsgeu_vx_u32m1_b32(vabs, kk, vl);
                    vuint32m1_t rem = __riscv_vremu_vx_u32m1(vabs, k, vl);
                    vbool32_t div0 = __riscv_vmand_mm_b32(
                        active, __riscv_vmseq_vx_u32m1_b32(rem, 0, vl), vl);

                    vcnt = __riscv_vadd_vx_i32m1_m(div0, vcnt, 2, vl);

                    vbool32_t square = __riscv_vmand_mm_b32(
                        div0, __riscv_vmseq_vx_u32m1_b32(vabs, kk, vl), vl);
                    vcnt = __riscv_vsub_vx_i32m1_m(square, vcnt, 1, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(buf0 + c), vcnt, vl);
            c += (int)vl;
        }
    }

    if (rows > 1) {
        const int *row1 = input + in_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);

            vint32m1_t v_sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
            vuint32m1_t sign_u = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
            vuint32m1_t vx_u = __riscv_vreinterpret_v_i32m1_u32m1(vx);
            vuint32m1_t vabs = __riscv_vxor_vv_u32m1(vx_u, sign_u, vl);
            vabs = __riscv_vsub_vv_u32m1(vabs, sign_u, vl);

            uint32_t abs_buf[vl];
            __riscv_vse32_v_u32m1(abs_buf, vabs, vl);
            uint32_t maxv = 0;
            for (size_t j = 0; j < vl; ++j) {
                uint32_t v = abs_buf[j];
                if (v > maxv) maxv = v;
            }

            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            if (maxv > 0) {
                for (uint32_t k = 1; k <= maxv / k; ++k) {
                    uint32_t kk = k * k;
                    vbool32_t active = __riscv_vmsgeu_vx_u32m1_b32(vabs, kk, vl);
                    vuint32m1_t rem = __riscv_vremu_vx_u32m1(vabs, k, vl);
                    vbool32_t div0 = __riscv_vmand_mm_b32(
                        active, __riscv_vmseq_vx_u32m1_b32(rem, 0, vl), vl);

                    vcnt = __riscv_vadd_vx_i32m1_m(div0, vcnt, 2, vl);

                    vbool32_t square = __riscv_vmand_mm_b32(
                        div0, __riscv_vmseq_vx_u32m1_b32(vabs, kk, vl), vl);
                    vcnt = __riscv_vsub_vx_i32m1_m(square, vcnt, 1, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(buf1 + c), vcnt, vl);
            c += (int)vl;
        }
    } else {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(buf1 + c), z, vl);
            c += (int)vl;
        }
    }

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(buf2 + c), z, vl);
            c += (int)vl;
        }
    }

    int *p_prev = buf2;
    int *p_curr = buf0;
    int *p_next = buf1;

    for (int r = 0; r < rows; ++r) {
        int *up = (r > 0) ? p_prev : zero_row;
        int *mid = p_curr;
        int *down = (r + 1 < rows) ? p_next : zero_row;
        int *out_row = output + r * out_stride;

        if (cols == 1) {
            long long s = (long long)up[0] + mid[0] + down[0];
            out_row[0] = (int)s;
        } else {
            {
                long long s0 = (long long)up[0] + mid[0] + down[0]
                             + (long long)up[1] + mid[1] + down[1];
                out_row[0] = (int)s0;
            }

            if (cols > 2) {
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                    vint32m1_t up_l = __riscv_vle32_v_i32m1((const int32_t *)(up + c - 1), vl);
                    vint32m1_t up_m = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                    vint32m1_t up_r = __riscv_vle32_v_i32m1((const int32_t *)(up + c + 1), vl);

                    vint32m1_t md_l = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
                    vint32m1_t md_m = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
                    vint32m1_t md_r = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

                    vint32m1_t dn_l = __riscv_vle32_v_i32m1((const int32_t *)(down + c - 1), vl);
                    vint32m1_t dn_m = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                    vint32m1_t dn_r = __riscv_vle32_v_i32m1((const int32_t *)(down + c + 1), vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, md_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, md_m, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, md_r, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, dn_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, dn_m, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, dn_r, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);
                    c += (int)vl;
                }
            }

            {
                int l = cols - 1;
                long long sl = (long long)up[l - 1] + mid[l - 1] + down[l - 1]
                             + (long long)up[l] + mid[l] + down[l];
                out_row[l] = (int)sl;
            }
        }

        int *reuse = p_prev;
        p_prev = p_curr;
        p_curr = p_next;
        p_next = reuse;

        if (r + 2 < rows) {
            const int *src = input + (r + 2) * in_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);

                vint32m1_t v_sign = __riscv_vsra_vx_i32m1(vx, 31, vl);
                vuint32m1_t sign_u = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
                vuint32m1_t vx_u = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vabs = __riscv_vxor_vv_u32m1(vx_u, sign_u, vl);
                vabs = __riscv_vsub_vv_u32m1(vabs, sign_u, vl);

                uint32_t abs_buf[vl];
                __riscv_vse32_v_u32m1(abs_buf, vabs, vl);
                uint32_t maxv = 0;
                for (size_t j = 0; j < vl; ++j) {
                    uint32_t v = abs_buf[j];
                    if (v > maxv) maxv = v;
                }

                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
                if (maxv > 0) {
                    for (uint32_t k = 1; k <= maxv / k; ++k) {
                        uint32_t kk = k * k;
                        vbool32_t active = __riscv_vmsgeu_vx_u32m1_b32(vabs, kk, vl);
                        vuint32m1_t rem = __riscv_vremu_vx_u32m1(vabs, k, vl);
                        vbool32_t div0 = __riscv_vmand_mm_b32(
                            active, __riscv_vmseq_vx_u32m1_b32(rem, 0, vl), vl);

                        vcnt = __riscv_vadd_vx_i32m1_m(div0, vcnt, 2, vl);

                        vbool32_t square = __riscv_vmand_mm_b32(
                            div0, __riscv_vmseq_vx_u32m1_b32(vabs, kk, vl), vl);
                        vcnt = __riscv_vsub_vx_i32m1_m(square, vcnt, 1, vl);
                    }
                }

                __riscv_vse32_v_i32m1((int32_t *)(p_next + c), vcnt, vl);
                c += (int)vl;
            }
        } else {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(p_next + c), z, vl);
                c += (int)vl;
            }
        }
    }
}

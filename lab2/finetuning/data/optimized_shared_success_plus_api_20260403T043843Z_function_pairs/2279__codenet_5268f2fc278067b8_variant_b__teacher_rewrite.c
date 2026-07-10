/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2279
 * Dataset record id: teacher::codenet_5268f2fc278067b8_variant_b::grounded_direct_v1
 * sample_id: codenet_5268f2fc278067b8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void neighborhood_swap19_scalar(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int rr = r - 1;
            int acc = 0;
            int n = 0;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr * src_stride + cc];
                        int sign = 1;
                        int mapped = 0;
                        int place = 1;

                        if (v < 0) {
                            sign = -1;
                            v = -v;
                        }

                        if (v == 0) {
                            mapped = 0;
                        } else {
                            while (v > 0) {
                                int d = v % 10;
                                if (d == 1) {
                                    d = 9;
                                } else if (d == 9) {
                                    d = 1;
                                }
                                mapped += d * place;
                                place *= 10;
                                v /= 10;
                            }
                        }

                        acc += mapped * sign;
                        n++;
                    }
                    cc++;
                }
                rr++;
            }
            dst[r * dst_stride + c] = (n > 0) ? (acc / n) : 0;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_swap19_scalar(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int row_prev[cols];
        int row_cur[cols];
        int row_next[cols];

        if (r > 0) {
            const int *src_row = src + (r - 1) * src_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);

                vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t mag_neg = __riscv_vrsub_vx_u32m1(ux, 0, vl);
                vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(ux, mag_neg, vneg, vl);

                vuint32m1_t mapped_u = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t place_u = __riscv_vmv_v_x_u32m1(1, vl);

                while (1) {
                    vbool32_t active = __riscv_vmsne_vx_u32m1_b32(mag, 0, vl);
                    if (__riscv_vcpop_m_b32(active, vl) == 0) {
                        break;
                    }

                    vuint32m1_t digit = __riscv_vremu_vx_u32m1(mag, 10, vl);
                    mag = __riscv_vdivu_vx_u32m1(mag, 10, vl);

                    vbool32_t is1 = __riscv_vmseq_vx_u32m1_b32(digit, 1, vl);
                    vbool32_t is9 = __riscv_vmseq_vx_u32m1_b32(digit, 9, vl);
                    digit = __riscv_vmerge_vxm_u32m1(digit, 9u, is1, vl);
                    digit = __riscv_vmerge_vxm_u32m1(digit, 1u, is9, vl);

                    mapped_u = __riscv_vadd_vv_u32m1(mapped_u, __riscv_vmul_vv_u32m1(digit, place_u, vl), vl);
                    place_u = __riscv_vmul_vx_u32m1(place_u, 10, vl);
                }

                vint32m1_t mapped = __riscv_vreinterpret_v_u32m1_i32m1(mapped_u);
                vint32m1_t mapped_neg_s = __riscv_vneg_v_i32m1(mapped, vl);
                mapped = __riscv_vmerge_vvm_i32m1(mapped, mapped_neg_s, vneg, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_prev + c), mapped, vl);
                c += (int)vl;
            }
        }

        {
            const int *src_row = src + r * src_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);

                vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t mag_neg = __riscv_vrsub_vx_u32m1(ux, 0, vl);
                vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(ux, mag_neg, vneg, vl);

                vuint32m1_t mapped_u = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t place_u = __riscv_vmv_v_x_u32m1(1, vl);

                while (1) {
                    vbool32_t active = __riscv_vmsne_vx_u32m1_b32(mag, 0, vl);
                    if (__riscv_vcpop_m_b32(active, vl) == 0) {
                        break;
                    }

                    vuint32m1_t digit = __riscv_vremu_vx_u32m1(mag, 10, vl);
                    mag = __riscv_vdivu_vx_u32m1(mag, 10, vl);

                    vbool32_t is1 = __riscv_vmseq_vx_u32m1_b32(digit, 1, vl);
                    vbool32_t is9 = __riscv_vmseq_vx_u32m1_b32(digit, 9, vl);
                    digit = __riscv_vmerge_vxm_u32m1(digit, 9u, is1, vl);
                    digit = __riscv_vmerge_vxm_u32m1(digit, 1u, is9, vl);

                    mapped_u = __riscv_vadd_vv_u32m1(mapped_u, __riscv_vmul_vv_u32m1(digit, place_u, vl), vl);
                    place_u = __riscv_vmul_vx_u32m1(place_u, 10, vl);
                }

                vint32m1_t mapped = __riscv_vreinterpret_v_u32m1_i32m1(mapped_u);
                vint32m1_t mapped_neg_s = __riscv_vneg_v_i32m1(mapped, vl);
                mapped = __riscv_vmerge_vvm_i32m1(mapped, mapped_neg_s, vneg, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_cur + c), mapped, vl);
                c += (int)vl;
            }
        }

        if (r + 1 < rows) {
            const int *src_row = src + (r + 1) * src_stride;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);

                vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t mag_neg = __riscv_vrsub_vx_u32m1(ux, 0, vl);
                vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(ux, mag_neg, vneg, vl);

                vuint32m1_t mapped_u = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t place_u = __riscv_vmv_v_x_u32m1(1, vl);

                while (1) {
                    vbool32_t active = __riscv_vmsne_vx_u32m1_b32(mag, 0, vl);
                    if (__riscv_vcpop_m_b32(active, vl) == 0) {
                        break;
                    }

                    vuint32m1_t digit = __riscv_vremu_vx_u32m1(mag, 10, vl);
                    mag = __riscv_vdivu_vx_u32m1(mag, 10, vl);

                    vbool32_t is1 = __riscv_vmseq_vx_u32m1_b32(digit, 1, vl);
                    vbool32_t is9 = __riscv_vmseq_vx_u32m1_b32(digit, 9, vl);
                    digit = __riscv_vmerge_vxm_u32m1(digit, 9u, is1, vl);
                    digit = __riscv_vmerge_vxm_u32m1(digit, 1u, is9, vl);

                    mapped_u = __riscv_vadd_vv_u32m1(mapped_u, __riscv_vmul_vv_u32m1(digit, place_u, vl), vl);
                    place_u = __riscv_vmul_vx_u32m1(place_u, 10, vl);
                }

                vint32m1_t mapped = __riscv_vreinterpret_v_u32m1_i32m1(mapped_u);
                vint32m1_t mapped_neg_s = __riscv_vneg_v_i32m1(mapped, vl);
                mapped = __riscv_vmerge_vvm_i32m1(mapped, mapped_neg_s, vneg, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row_next + c), mapped, vl);
                c += (int)vl;
            }
        }

        int *dst_row = dst + r * dst_stride;

        if (cols > 0) {
            int acc = 0;
            int n = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    const int *row_buf = (dr == -1) ? row_prev : (dr == 0 ? row_cur : row_next);
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = dc;
                        if (cc >= 0 && cc < cols) {
                            acc += row_buf[cc];
                            n++;
                        }
                        dc++;
                    }
                }
                dr++;
            }
            dst_row[0] = (n > 0) ? (acc / n) : 0;
        }

        if (cols > 2) {
            int nrow = 1 + (r > 0) + (r + 1 < rows);
            int n = nrow * 3;
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                {
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c - 1), vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                }

                if (r > 0) {
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                }

                if (r + 1 < rows) {
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
                    vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);
                    vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, vc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
                }

                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vacc, n, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vavg, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c0 = cols - 1;
            int acc = 0;
            int n = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    const int *row_buf = (dr == -1) ? row_prev : (dr == 0 ? row_cur : row_next);
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c0 + dc;
                        if (cc >= 0 && cc < cols) {
                            acc += row_buf[cc];
                            n++;
                        }
                        dc++;
                    }
                }
                dr++;
            }
            dst_row[c0] = (n > 0) ? (acc / n) : 0;
        }

        r++;
    }
}

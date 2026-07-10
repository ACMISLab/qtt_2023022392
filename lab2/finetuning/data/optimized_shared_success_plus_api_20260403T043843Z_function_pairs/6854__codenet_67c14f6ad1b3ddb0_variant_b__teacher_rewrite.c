/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6854
 * Dataset record id: teacher::codenet_67c14f6ad1b3ddb0_variant_b::grounded_direct_v1
 * sample_id: codenet_67c14f6ad1b3ddb0_variant_b
 * split: val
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
long long neighborhood_digit_sum_3x3(const int *matrix, int rows, int cols, int stride, int *out, int out_stride) {
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return 0;
    }

    long long weighted_total = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int cell_sum = 0;

            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                int row_base = nr * stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int v = matrix[row_base + nc];
                    unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digit_sum = 0;

                    while (x != 0u) {
                        digit_sum += (int)(x % 10u);
                        x /= 10u;
                    }

                    cell_sum += digit_sum;
                }
            }

            out[r * out_stride + c] = cell_sum;
            weighted_total += (long long)cell_sum * (long long)(r + 1) * (long long)(c + 1);
        }
    }

    return weighted_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long neighborhood_digit_sum_3x3(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        long long weighted_total = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int cell_sum = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int row_base = nr * stride;
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int v = matrix[row_base + nc];
                        unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                        int digit_sum = 0;
                        while (x != 0u) {
                            digit_sum += (int)(x % 10u);
                            x /= 10u;
                        }
                        cell_sum += digit_sum;
                    }
                }
                out[r * out_stride + c] = cell_sum;
                weighted_total += (long long)cell_sum * (long long)(r + 1) * (long long)(c + 1);
            }
        }
        return weighted_total;
    }

    long long weighted_total_scalar = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint64m2_t vwt_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int cell_sum = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digit_sum = 0;
                    while (x != 0u) {
                        digit_sum += (int)(x % 10u);
                        x /= 10u;
                    }
                    cell_sum += digit_sum;
                }
            }
            out[r * out_stride + c] = cell_sum;
            weighted_total_scalar += (long long)cell_sum * (long long)(r + 1) * (long long)(c + 1);
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int cell_sum = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                int row_base = nr * stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digit_sum = 0;
                    while (x != 0u) {
                        digit_sum += (int)(x % 10u);
                        x /= 10u;
                    }
                    cell_sum += digit_sum;
                }
            }
            out[r * out_stride + c] = cell_sum;
            weighted_total_scalar += (long long)cell_sum * (long long)(r + 1) * (long long)(c + 1);
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        {
            int c = 0;
            int cell_sum = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                int row_base = nr * stride;
                for (int nc = c - 1; nc <= c + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digit_sum = 0;
                    while (x != 0u) {
                        digit_sum += (int)(x % 10u);
                        x /= 10u;
                    }
                    cell_sum += digit_sum;
                }
            }
            out[r * out_stride + c] = cell_sum;
            weighted_total_scalar += (long long)cell_sum * (long long)(r + 1) * (long long)(c + 1);
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c + (int)vlmax <= interior_end) {
            size_t vl = vlmax;

            const int *rowm1 = matrix + (r - 1) * stride + c;
            const int *row0 = matrix + r * stride + c;
            const int *rowp1 = matrix + (r + 1) * stride + c;

            vuint32m1_t vcell = __riscv_vmv_v_x_u32m1(0u, vl);

            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(rowm1 - 1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }
            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(rowm1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }
            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(rowm1 + 1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }

            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(row0 - 1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }
            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(row0, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }
            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(row0 + 1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }

            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(rowp1 - 1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }
            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(rowp1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }
            {
                vint32m1_t vv = __riscv_vle32_v_i32m1(rowp1 + 1, vl);
                vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vl);
                vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vl), vs, vl);
                vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(va);
                vuint32m1_t s = __riscv_vmv_v_x_u32m1(0u, vl);
                for (int it = 0; it < 10; ++it) {
                    s = __riscv_vadd_vv_u32m1(s, __riscv_vremu_vx_u32m1(x, 10u, vl), vl);
                    x = __riscv_vdivu_vx_u32m1(x, 10u, vl);
                }
                vcell = __riscv_vadd_vv_u32m1(vcell, s, vl);
            }

            vint32m1_t vcell_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vcell);
            __riscv_vse32_v_i32m1(out + r * out_stride + c, vcell_i32, vl);

            vint64m2_t vcell_i64 = __riscv_vsext_vf2_i64m2(vcell_i32, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcolp1 = __riscv_vadd_vx_u32m1(vid, (uint32_t)(c + 1), vl);
            vuint64m2_t vcol_u64 = __riscv_vzext_vf2_u64m2(vcolp1, vl);
            vint64m2_t vcol_i64 = __riscv_vreinterpret_v_u64m2_i64m2(vcol_u64);
            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vcell_i64, vcol_i64, vl);
            vprod = __riscv_vmul_vx_i64m2(vprod, (int64_t)(r + 1), vl);
            vwt_acc = __riscv_vadd_vv_i64m2(vwt_acc, vprod, vl);

            c += (int)vl;
        }

        for (; c < cols - 1; ++c) {
            int cell_sum = 0;
            const int *rowm1 = matrix + (r - 1) * stride + c;
            const int *row0 = matrix + r * stride + c;
            const int *rowp1 = matrix + (r + 1) * stride + c;
            int v;
            unsigned int x;
            int digit_sum;

            v = rowm1[-1];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = rowm1[0];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = rowm1[1];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = row0[-1];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = row0[0];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = row0[1];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = rowp1[-1];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = rowp1[0];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            v = rowp1[1];
            x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            digit_sum = 0;
            while (x != 0u) {
                digit_sum += (int)(x % 10u);
                x /= 10u;
            }
            cell_sum += digit_sum;

            out[r * out_stride + c] = cell_sum;
            weighted_total_scalar += (long long)cell_sum * (long long)(r + 1) * (long long)(c + 1);
        }

        {
            int c_last = cols - 1;
            int cell_sum = 0;
            for (int nr = r - 1; nr <= r + 1; ++nr) {
                int row_base = nr * stride;
                for (int nc = c_last - 1; nc <= c_last + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[row_base + nc];
                    unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digit_sum = 0;
                    while (x != 0u) {
                        digit_sum += (int)(x % 10u);
                        x /= 10u;
                    }
                    cell_sum += digit_sum;
                }
            }
            out[r * out_stride + c_last] = cell_sum;
            weighted_total_scalar += (long long)cell_sum * (long long)(r + 1) * (long long)(c_last + 1);
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vwt_acc, vzero, vlmax);
    int64_t buf[1];
    __riscv_vse64_v_i64m1(buf, vred, 1);
    return weighted_total_scalar + (long long)buf[0];
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4640
 * Dataset record id: teacher::codenet_b357aad07583ba9f_variant_b::grounded_direct_v1
 * sample_id: codenet_b357aad07583ba9f_variant_b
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
int matrix_neighbor_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int i = 0;
    int checksum = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int di = -1;
            unsigned int g = 0;

            while (di <= 1) {
                int dj = -1;
                while (dj <= 1) {
                    int ni = i + di;
                    int nj = j + dj;

                    if ((di != 0 || dj != 0) && ni >= 0 && ni < rows && nj >= 0 && nj < cols) {
                        int value = src[ni * stride + nj];
                        unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                        if (g == 0u) {
                            g = u;
                        } else {
                            unsigned int a = g;
                            unsigned int b = u;

                            if (b > a) {
                                unsigned int t = a;
                                a = b;
                                b = t;
                            }

                            while (b != 0u) {
                                unsigned int r = a % b;
                                a = b;
                                b = r;
                            }
                            g = a;
                        }
                    }

                    dj++;
                }
                di++;
            }

            dst[i * stride + j] = (int)g;
            checksum += (int)(g & 0x7fffffffU);
            j++;
        }
        i++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int checksum = 0;

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                unsigned int g = 0u;
                for (int di = -1; di <= 1; ++di) {
                    for (int dj = -1; dj <= 1; ++dj) {
                        int ni = i + di;
                        int nj = j + dj;
                        if ((di == 0 && dj == 0) || ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                            continue;
                        }

                        int value = src[ni * stride + nj];
                        unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                        unsigned int a = g;
                        unsigned int b = u;
                        while (b != 0u) {
                            unsigned int r = a % b;
                            a = b;
                            b = r;
                        }
                        g = a;
                    }
                }

                dst[i * stride + j] = (int)g;
                checksum += (int)(g & 0x7fffffffU);
            }
        }
        return checksum;
    }

    // Top row
    {
        int i = 0;
        for (int j = 0; j < cols; ++j) {
            unsigned int g = 0u;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int ni = i + di;
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                        continue;
                    }

                    int value = src[ni * stride + nj];
                    unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                    unsigned int a = g;
                    unsigned int b = u;
                    while (b != 0u) {
                        unsigned int r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }

            dst[i * stride + j] = (int)g;
            checksum += (int)(g & 0x7fffffffU);
        }
    }

    // Bottom row
    {
        int i = rows - 1;
        for (int j = 0; j < cols; ++j) {
            unsigned int g = 0u;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int ni = i + di;
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                        continue;
                    }

                    int value = src[ni * stride + nj];
                    unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                    unsigned int a = g;
                    unsigned int b = u;
                    while (b != 0u) {
                        unsigned int r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }

            dst[i * stride + j] = (int)g;
            checksum += (int)(g & 0x7fffffffU);
        }
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    int vl_i = (int)vl;
    int interior = cols - 2;
    int vec_cols = (interior / vl_i) * vl_i;

    vint32m1_t v_checksum = __riscv_vmv_v_x_i32m1(0, vl);

    for (int i = 1; i < rows - 1; ++i) {
        // Left border column
        {
            int j = 0;
            unsigned int g = 0u;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int ni = i + di;
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                        continue;
                    }

                    int value = src[ni * stride + nj];
                    unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                    unsigned int a = g;
                    unsigned int b = u;
                    while (b != 0u) {
                        unsigned int r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }
            dst[i * stride + j] = (int)g;
            checksum += (int)(g & 0x7fffffffU);
        }

        const int *row_t = src + (i - 1) * stride;
        const int *row_m = src + i * stride;
        const int *row_b = src + (i + 1) * stride;

        int j = 1;
        for (; j < 1 + vec_cols; j += vl_i) {
            vint32m1_t v_tl = __riscv_vle32_v_i32m1(row_t + (j - 1), vl);
            vint32m1_t v_tc = __riscv_vle32_v_i32m1(row_t + j, vl);
            vint32m1_t v_tr = __riscv_vle32_v_i32m1(row_t + (j + 1), vl);
            vint32m1_t v_ml = __riscv_vle32_v_i32m1(row_m + (j - 1), vl);
            vint32m1_t v_mr = __riscv_vle32_v_i32m1(row_m + (j + 1), vl);
            vint32m1_t v_bl = __riscv_vle32_v_i32m1(row_b + (j - 1), vl);
            vint32m1_t v_bc = __riscv_vle32_v_i32m1(row_b + j, vl);
            vint32m1_t v_br = __riscv_vle32_v_i32m1(row_b + (j + 1), vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v_tl, 0, vl);
            vint32m1_t v_tl_abs = __riscv_vmerge_vvm_i32m1(v_tl, __riscv_vsub_vv_i32m1(vzero, v_tl, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_tc, 0, vl);
            vint32m1_t v_tc_abs = __riscv_vmerge_vvm_i32m1(v_tc, __riscv_vsub_vv_i32m1(vzero, v_tc, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_tr, 0, vl);
            vint32m1_t v_tr_abs = __riscv_vmerge_vvm_i32m1(v_tr, __riscv_vsub_vv_i32m1(vzero, v_tr, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_ml, 0, vl);
            vint32m1_t v_ml_abs = __riscv_vmerge_vvm_i32m1(v_ml, __riscv_vsub_vv_i32m1(vzero, v_ml, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_mr, 0, vl);
            vint32m1_t v_mr_abs = __riscv_vmerge_vvm_i32m1(v_mr, __riscv_vsub_vv_i32m1(vzero, v_mr, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_bl, 0, vl);
            vint32m1_t v_bl_abs = __riscv_vmerge_vvm_i32m1(v_bl, __riscv_vsub_vv_i32m1(vzero, v_bl, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_bc, 0, vl);
            vint32m1_t v_bc_abs = __riscv_vmerge_vvm_i32m1(v_bc, __riscv_vsub_vv_i32m1(vzero, v_bc, vl), mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v_br, 0, vl);
            vint32m1_t v_br_abs = __riscv_vmerge_vvm_i32m1(v_br, __riscv_vsub_vv_i32m1(vzero, v_br, vl), mneg, vl);

            vuint32m1_t g = __riscv_vreinterpret_v_i32m1_u32m1(v_tl_abs);

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_tc_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_tr_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_ml_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_mr_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_bl_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_bc_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            {
                vuint32m1_t a = g;
                vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(v_br_abs);
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                while (__riscv_vcpop_m_b32(mb, vl) != 0) {
                    vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                    a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                    b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
                    mb = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
                }
                g = a;
            }

            __riscv_vse32_v_i32m1(dst + i * stride + j, __riscv_vreinterpret_v_u32m1_i32m1(g), vl);

            vuint32m1_t gmask = __riscv_vand_vx_u32m1(g, 0x7fffffffU, vl);
            v_checksum = __riscv_vadd_vv_i32m1(v_checksum, __riscv_vreinterpret_v_u32m1_i32m1(gmask), vl);
        }

        for (; j < cols - 1; ++j) {
            unsigned int g = 0u;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int ni = i + di;
                    int nj = j + dj;
                    if ((di == 0 && dj == 0) || ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                        continue;
                    }

                    int value = src[ni * stride + nj];
                    unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                    unsigned int a = g;
                    unsigned int b = u;
                    while (b != 0u) {
                        unsigned int r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }

            dst[i * stride + j] = (int)g;
            checksum += (int)(g & 0x7fffffffU);
        }

        // Right border column
        {
            int jj = cols - 1;
            unsigned int g = 0u;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int ni = i + di;
                    int nj = jj + dj;
                    if ((di == 0 && dj == 0) || ni < 0 || ni >= rows || nj < 0 || nj >= cols) {
                        continue;
                    }

                    int value = src[ni * stride + nj];
                    unsigned int u = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;

                    unsigned int a = g;
                    unsigned int b = u;
                    while (b != 0u) {
                        unsigned int r = a % b;
                        a = b;
                        b = r;
                    }
                    g = a;
                }
            }

            dst[i * stride + jj] = (int)g;
            checksum += (int)(g & 0x7fffffffU);
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v_checksum, vzero, vl);
    int vpart = 0;
    __riscv_vse32_v_i32m1(&vpart, vred, 1);
    checksum += vpart;

    return checksum;
}

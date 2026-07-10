/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2622
 * Dataset record id: teacher::codenet_5f4a823f85866bc7_variant_b::grounded_direct_v1
 * sample_id: codenet_5f4a823f85866bc7_variant_b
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
int prime_band_block_stencil(int rows, int cols, const int input[rows][cols], int output[rows][cols], int prime_mask[]) {
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0 || prime_mask == 0) {
        return 0;
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 0; i <= limit; ++i) {
        prime_mask[i] = 1;
    }
    prime_mask[0] = 0;
    if (limit >= 1) {
        prime_mask[1] = 0;
    }

    for (int i = 2; i * i <= limit; ++i) {
        if (prime_mask[i]) {
            for (int j = i * i; j <= limit; j += i) {
                prime_mask[j] = 0;
            }
        }
    }

    int total = 0;
    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = input[r][c];
                    if (r > 0) acc += input[r - 1][c];
                    if (r + 1 < rows) acc += input[r + 1][c];
                    if (c > 0) acc += input[r][c - 1];
                    if (c + 1 < cols) acc += input[r][c + 1];

                    int band = (r < c ? r : c) + 1;
                    if (prime_mask[band]) {
                        output[r][c] = acc;
                    } else {
                        output[r][c] = input[r][c] * 2 - acc;
                    }
                    total += output[r][c];
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_band_block_stencil(int rows, int cols, const int input[rows][cols], int output[rows][cols],
                             int prime_mask[])
{
    if (rows <= 0 || cols <= 0 || input == 0 || output == 0 || prime_mask == 0) {
        return 0;
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 0; i <= limit; ++i) {
        prime_mask[i] = 1;
    }
    prime_mask[0] = 0;
    if (limit >= 1) {
        prime_mask[1] = 0;
    }

    for (int i = 2; i * i <= limit; ++i) {
        if (prime_mask[i]) {
            for (int j = i * i; j <= limit; j += i) {
                prime_mask[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r + 1 == rows || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int acc = input[r][c];
                if (r > 0) acc += input[r - 1][c];
                if (r + 1 < rows) acc += input[r + 1][c];
                if (c > 0) acc += input[r][c - 1];
                if (c + 1 < cols) acc += input[r][c + 1];

                int band = (r < c ? r : c) + 1;
                if (prime_mask[band]) {
                    output[r][c] = acc;
                } else {
                    output[r][c] = input[r][c] * 2 - acc;
                }
            }
            continue;
        }

        {
            int c = 0;
            int acc = input[r][c] + input[r - 1][c] + input[r + 1][c] + input[r][c + 1];
            if (prime_mask[1]) {
                output[r][c] = acc;
            } else {
                output[r][c] = input[r][c] * 2 - acc;
            }
        }

        int c = 1;
        int interior_end = cols - 1;
        int left_end = (r < interior_end) ? r : interior_end;

        if (c < left_end) {
            int seg_end = left_end;
            int seg_len = seg_end - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)seg_len);

            for (; c + (int)vl <= seg_end; c += (int)vl) {
                const int32_t *pcur = (const int32_t *)&input[r][c];
                const int32_t *pup = (const int32_t *)&input[r - 1][c];
                const int32_t *pdown = (const int32_t *)&input[r + 1][c];
                const int32_t *pleft = (const int32_t *)&input[r][c - 1];
                const int32_t *pright = (const int32_t *)&input[r][c + 1];

                vint32m1_t vcur = __riscv_vle32_v_i32m1(pcur, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(pup, vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1(pdown, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(pleft, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(pright, vl);

                vint32m1_t vacc = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vdown, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

                vint32m1_t vdouble = __riscv_vadd_vv_i32m1(vcur, vcur, vl);
                vint32m1_t valt = __riscv_vsub_vv_i32m1(vdouble, vacc, vl);

                vint32m1_t vpm = __riscv_vle32_v_i32m1((const int32_t *)(prime_mask + c + 1), vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vacc, valt, vl);
                vint32m1_t vsel = __riscv_vmul_vv_i32m1(vpm, vdiff, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(valt, vsel, vl);

                __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vout, vl);
            }

            for (; c < seg_end; ++c) {
                int acc = input[r][c] + input[r - 1][c] + input[r + 1][c] + input[r][c - 1] +
                          input[r][c + 1];
                int band = c + 1;
                if (prime_mask[band]) {
                    output[r][c] = acc;
                } else {
                    output[r][c] = input[r][c] * 2 - acc;
                }
            }
        }

        if (c < interior_end) {
            int seg_end = interior_end;
            int seg_len = seg_end - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)seg_len);

            int pm = prime_mask[r + 1];
            if (pm) {
                for (; c + (int)vl <= seg_end; c += (int)vl) {
                    const int32_t *pcur = (const int32_t *)&input[r][c];
                    const int32_t *pup = (const int32_t *)&input[r - 1][c];
                    const int32_t *pdown = (const int32_t *)&input[r + 1][c];
                    const int32_t *pleft = (const int32_t *)&input[r][c - 1];
                    const int32_t *pright = (const int32_t *)&input[r][c + 1];

                    vint32m1_t vcur = __riscv_vle32_v_i32m1(pcur, vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1(pup, vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(pdown, vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(pleft, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(pright, vl);

                    vint32m1_t vacc = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vdown, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

                    __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vacc, vl);
                }

                for (; c < seg_end; ++c) {
                    int acc = input[r][c] + input[r - 1][c] + input[r + 1][c] + input[r][c - 1] +
                              input[r][c + 1];
                    output[r][c] = acc;
                }
            } else {
                for (; c + (int)vl <= seg_end; c += (int)vl) {
                    const int32_t *pcur = (const int32_t *)&input[r][c];
                    const int32_t *pup = (const int32_t *)&input[r - 1][c];
                    const int32_t *pdown = (const int32_t *)&input[r + 1][c];
                    const int32_t *pleft = (const int32_t *)&input[r][c - 1];
                    const int32_t *pright = (const int32_t *)&input[r][c + 1];

                    vint32m1_t vcur = __riscv_vle32_v_i32m1(pcur, vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1(pup, vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(pdown, vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(pleft, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(pright, vl);

                    vint32m1_t vacc = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vdown, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

                    vint32m1_t vdouble = __riscv_vadd_vv_i32m1(vcur, vcur, vl);
                    vint32m1_t vout = __riscv_vsub_vv_i32m1(vdouble, vacc, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vout, vl);
                }

                for (; c < seg_end; ++c) {
                    int acc = input[r][c] + input[r - 1][c] + input[r + 1][c] + input[r][c - 1] +
                              input[r][c + 1];
                    output[r][c] = input[r][c] * 2 - acc;
                }
            }
        }

        {
            int c2 = cols - 1;
            int acc = input[r][c2] + input[r - 1][c2] + input[r + 1][c2] + input[r][c2 - 1];
            int band = (r < c2 ? r : c2) + 1;
            if (prime_mask[band]) {
                output[r][c2] = acc;
            } else {
                output[r][c2] = input[r][c2] * 2 - acc;
            }
        }
    }

    int total = 0;
    {
        size_t len = (size_t)rows * (size_t)cols;
        const int *flat = &output[0][0];

        size_t vl = __riscv_vsetvl_e32m1(len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        size_t i = 0;
        for (; i + vl <= len; i += vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(flat + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }
        for (; i < len; ++i) {
            total += flat[i];
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total;
}

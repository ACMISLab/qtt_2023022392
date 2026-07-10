/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1978
 * Dataset record id: teacher::codenet_47820a174d82dada_variant_b::grounded_direct_v1
 * sample_id: codenet_47820a174d82dada_variant_b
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
long blocked_neighborhood_accumulate(const char *str, const int *matrix, int rows, int cols, int stride)
{
    long result = 0;
    char numberBuffer[11];
    int lead = 0;

    if (!str || !matrix || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    while (str[lead] == ' ' || str[lead] == '\t') {
        lead++;
    }
    str = str + lead;

    int count = 0;
    while (count < 10 && str[count] >= '0' && str[count] <= '9') {
        numberBuffer[count] = str[count];
        count++;
    }
    numberBuffer[count] = '\0';

    int radius = 1;
    if (count > 0) {
        int i = 0;
        radius = 0;
        while (i < count) {
            radius = radius * 10 + (numberBuffer[i] - '0');
            i++;
        }
        if (radius < 1) {
            radius = 1;
        }
        if (radius > 4) {
            radius = 4;
        }
    }

    if (rows <= 2 * radius || cols <= 2 * radius) {
        return 0;
    }

    int block = radius + 2;
    int br = radius;
    while (br < rows - radius) {
        int bc = radius;
        int rEnd = br + block;
        if (rEnd > rows - radius) {
            rEnd = rows - radius;
        }

        while (bc < cols - radius) {
            int cEnd = bc + block;
            if (cEnd > cols - radius) {
                cEnd = cols - radius;
            }

            int r = br;
            while (r < rEnd) {
                const int *centerRow = matrix + r * stride;
                int c = bc;
                while (c < cEnd) {
                    long neighborhood = 0;
                    int rr = r - radius;
                    while (rr <= r + radius) {
                        const int *scanRow = matrix + rr * stride;
                        int cc = c - radius;
                        while (cc <= c + radius) {
                            neighborhood += scanRow[cc];
                            cc++;
                        }
                        rr++;
                    }

                    result += neighborhood * (long)centerRow[c];
                    c++;
                }
                r++;
            }
            bc += block;
        }
        br += block;
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long blocked_neighborhood_accumulate(const char *str, const int *matrix, int rows, int cols, int stride)
{
    char numberBuffer[11];
    int lead = 0;

    if (!str || !matrix || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    while (str[lead] == ' ' || str[lead] == '\t') {
        lead++;
    }
    str = str + lead;

    int count = 0;
    while (count < 10 && str[count] >= '0' && str[count] <= '9') {
        numberBuffer[count] = str[count];
        count++;
    }
    numberBuffer[count] = '\0';

    int radius = 1;
    if (count > 0) {
        int i = 0;
        radius = 0;
        while (i < count) {
            radius = radius * 10 + (numberBuffer[i] - '0');
            i++;
        }
        if (radius < 1) {
            radius = 1;
        }
        if (radius > 4) {
            radius = 4;
        }
    }

    if (rows <= 2 * radius || cols <= 2 * radius) {
        return 0;
    }

    int interior_cols = cols - 2 * radius;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)interior_cols);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int block = radius + 2;
    int br = radius;
    while (br < rows - radius) {
        int bc = radius;
        int rEnd = br + block;
        if (rEnd > rows - radius) {
            rEnd = rows - radius;
        }

        while (bc < cols - radius) {
            int cEnd = bc + block;
            if (cEnd > cols - radius) {
                cEnd = cols - radius;
            }

            int r = br;
            while (r < rEnd) {
                const int *centerRow = matrix + r * stride;
                int c = bc;

                while (c < cEnd) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cEnd - c));
                    vint64m2_t vneigh = __riscv_vmv_v_x_i64m2(0, vl);

                    int rr = r - radius;
                    while (rr <= r + radius) {
                        const int *scanRow = matrix + rr * stride;
                        int dx = -radius;
                        while (dx <= radius) {
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(scanRow + c + dx), vl);
                            vneigh = __riscv_vadd_vv_i64m2(vneigh, __riscv_vsext_vf2_i64m2(v, vl), vl);
                            dx++;
                        }
                        rr++;
                    }

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(centerRow + c), vl);
                    vint64m2_t vcenter64 = __riscv_vsext_vf2_i64m2(vcenter, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vmul_vv_i64m2(vneigh, vcenter64, vl), vl);

                    c += (int)vl;
                }

                r++;
            }

            bc += block;
        }

        br += block;
    }

    vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
    long result = 0;
    __riscv_vse64_v_i64m1(&result, red, __riscv_vsetvl_e64m1(1));
    return result;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3815
 * Dataset record id: teacher::codenet_9250ebc80854d93c_variant_a::grounded_direct_v1
 * sample_id: codenet_9250ebc80854d93c_variant_a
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
int count_digit_decompositions(int depth, int target, const int *penalty, int penalty_len, unsigned long long *table, unsigned long long *level_reduce)
{
    if (depth <= 0 || target < 0 || table == 0 || level_reduce == 0) {
        return 0;
    }

    int cols = target + 1;
    int total_cells = (depth + 1) * cols;
    for (int i = 0; i < total_cells; ++i) {
        table[i] = 0;
    }
    table[0] = 1;
    level_reduce[0] = 1;

    for (int d = 1; d <= depth; ++d) {
        unsigned long long *prev = table + (d - 1) * cols;
        unsigned long long *cur = table + d * cols;

        for (int s = 0; s <= target; ++s) {
            unsigned long long ways = 0;
            for (int digit = 0; digit <= 9; ++digit) {
                int rest = s - digit;
                if (rest < 0) {
                    break;
                }

                unsigned long long v = prev[rest];
                if (penalty != 0 && digit < penalty_len && penalty[digit] > 0) {
                    unsigned long long p = (unsigned long long)penalty[digit];
                    v = (v > p) ? (v - p) : 0;
                }
                if ((digit & 1) != 0 && v > 0) {
                    v -= v / 8;
                }
                ways += v;
            }
            cur[s] = ways;
        }

        unsigned long long reduced = 0;
        for (int s = d & 1; s <= target; s += 2) {
            reduced += cur[s];
        }
        level_reduce[d] = reduced;
    }

    return (int)(table[depth * cols + target] & 0x7fffffffU);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int count_digit_decompositions(int depth, int target, const int *penalty, int penalty_len,
                               unsigned long long *table, unsigned long long *level_reduce)
{
    if (depth <= 0 || target < 0 || table == 0 || level_reduce == 0) {
        return 0;
    }

    const int cols = target + 1;
    const int total_cells = (depth + 1) * cols;

    for (int i = 0; i < total_cells;) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(total_cells - i));
        vuint64m2_t vzero = __riscv_vmv_v_x_u64m2(0, vl);
        __riscv_vse64_v_u64m2((uint64_t *)(table + i), vzero, vl);
        i += (int)vl;
    }

    table[0] = 1;
    level_reduce[0] = 1;

    for (int d = 1; d <= depth; ++d) {
        unsigned long long *prev = table + (ptrdiff_t)(d - 1) * (ptrdiff_t)cols;
        unsigned long long *cur = table + (ptrdiff_t)d * (ptrdiff_t)cols;

        for (int digit = 0; digit <= 9 && digit <= target; ++digit) {
            uint64_t p = 0;
            if (penalty != 0 && digit < penalty_len && penalty[digit] > 0) {
                p = (uint64_t)(unsigned int)penalty[digit];
            }

            const int max_rest = target - digit;
            int rest = 0;

            if (p != 0) {
                while (rest <= max_rest) {
                    size_t vl = __riscv_vsetvl_e64m2((size_t)(max_rest - rest + 1));

                    vuint64m2_t vprev = __riscv_vle64_v_u64m2((const uint64_t *)(prev + rest), vl);
                    vuint64m2_t vminus = __riscv_vsub_vx_u64m2(vprev, p, vl);
                    vbool32_t gt = __riscv_vmsgtu_vx_u64m2_b32(vprev, p, vl);
                    vuint64m2_t vzero = __riscv_vmv_v_x_u64m2(0, vl);
                    vuint64m2_t v = __riscv_vmerge_vvm_u64m2(vzero, vminus, gt, vl);

                    if ((digit & 1) != 0) {
                        v = __riscv_vsub_vv_u64m2(v, __riscv_vsrl_vx_u64m2(v, 3, vl), vl);
                    }

                    vuint64m2_t vcur = __riscv_vle64_v_u64m2((const uint64_t *)(cur + digit + rest),
                                                            vl);
                    vcur = __riscv_vadd_vv_u64m2(vcur, v, vl);
                    __riscv_vse64_v_u64m2((uint64_t *)(cur + digit + rest), vcur, vl);

                    rest += (int)vl;
                }
            } else {
                while (rest <= max_rest) {
                    size_t vl = __riscv_vsetvl_e64m2((size_t)(max_rest - rest + 1));

                    vuint64m2_t v = __riscv_vle64_v_u64m2((const uint64_t *)(prev + rest), vl);
                    if ((digit & 1) != 0) {
                        v = __riscv_vsub_vv_u64m2(v, __riscv_vsrl_vx_u64m2(v, 3, vl), vl);
                    }

                    vuint64m2_t vcur = __riscv_vle64_v_u64m2((const uint64_t *)(cur + digit + rest),
                                                            vl);
                    vcur = __riscv_vadd_vv_u64m2(vcur, v, vl);
                    __riscv_vse64_v_u64m2((uint64_t *)(cur + digit + rest), vcur, vl);

                    rest += (int)vl;
                }
            }
        }

        uint64_t reduced = 0;
        const int start = d & 1;
        if (start <= target) {
            const int count = ((target - start) >> 1) + 1;
            const ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(unsigned long long);

            size_t vlmax = __riscv_vsetvl_e64m2((size_t)count);
            vuint64m2_t vsum = __riscv_vmv_v_x_u64m2(0, vlmax);

            int idx = 0;
            while (idx < count) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(count - idx));
                vuint64m2_t vvals = __riscv_vlse64_v_u64m2(
                    (const uint64_t *)(cur + start + (idx << 1)), byte_stride, vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, vvals, vl);
                idx += (int)vl;
            }

            vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
            vuint64m1_t vreduced = __riscv_vredsum_vs_u64m2_u64m1(vsum, vzero, vlmax);
            size_t vl1 = __riscv_vsetvl_e64m1(1);
            uint64_t buf[1];
            __riscv_vse64_v_u64m1(buf, vreduced, vl1);
            reduced = buf[0];
        }
        level_reduce[d] = reduced;
    }

    return (int)(table[(ptrdiff_t)depth * (ptrdiff_t)cols + target] & 0x7fffffffU);
}

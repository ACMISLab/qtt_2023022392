/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2709
 * Dataset record id: teacher::codenet_6402c159b2d73e51_variant_a::grounded_direct_v1
 * sample_id: codenet_6402c159b2d73e51_variant_a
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
int reduce_with_unused_digits(const int *used_num, int used_count,
                              const int *values, int length, int stride,
                              int target, int *picked, int picked_cap) {
    int chosen_count = 0;
    int accumulated = 0;

    if (values == 0 || picked == 0 || length <= 0 || stride <= 0 || picked_cap <= 0 || target <= 0) {
        return 0;
    }

    for (int d = 0; d < 10; ++d) {
        int is_used = 0;
        if (used_num != 0) {
            for (int u = 0; u < used_count; ++u) {
                if (used_num[u] == d) {
                    is_used = 1;
                    break;
                }
            }
        }
        if (is_used) {
            continue;
        }

        if (chosen_count >= picked_cap) {
            break;
        }

        int local = 0;
        for (int idx = d; idx < length; idx += stride) {
            int x = *(values + idx);
            if ((idx & 1) == 0) {
                local += x;
            } else if (x > 0) {
                local += x / 2;
            } else {
                local -= x;
            }
        }

        if (local <= 0) {
            continue;
        }

        picked[chosen_count++] = d;

        if (accumulated + local >= target) {
            accumulated = target;
            break;
        }
        accumulated += local;
    }

    for (int i = chosen_count; i < picked_cap; ++i) {
        picked[i] = -1;
    }

    return accumulated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_with_unused_digits(const int *used_num, int used_count, const int *values, int length, int stride, int target, int *picked, int picked_cap)
{
    int chosen_count = 0;
    int accumulated = 0;

    if (values == 0 || picked == 0 || length <= 0 || stride <= 0 || picked_cap <= 0 || target <= 0) {
        return 0;
    }

    for (int d = 0; d < 10; ++d) {
        int is_used = 0;
        if (used_num != 0) {
            for (int u = 0; u < used_count; ++u) {
                if (used_num[u] == d) {
                    is_used = 1;
                    break;
                }
            }
        }
        if (is_used) {
            continue;
        }

        if (chosen_count >= picked_cap) {
            break;
        }

        int local = 0;
        if (d < length) {
            int count = (length - 1 - d) / stride + 1;
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            const int *src = values + d;

            int i = 0;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            if ((stride & 1) == 0) {
                if ((d & 1) == 0) {
                    for (; i + (int)vlmax <= count; i += (int)vlmax) {
                        vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vx, vlmax);
                    }
                } else {
                    for (; i + (int)vlmax <= count; i += (int)vlmax) {
                        vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
                        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vx, 1, vlmax);
                        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vx, 0, vlmax);
                        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vlmax);
                        vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vneg, vhalf, mpos, vlmax);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vodd, vlmax);
                    }
                }
            } else {
                vuint32m1_t vlane = __riscv_vid_v_u32m1(vlmax);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vlane, 1u, vlmax);

                for (; i + (int)vlmax <= count; i += (int)vlmax) {
                    vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
                    uint32_t base_parity = (uint32_t)((d + i) & 1);
                    vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vpar, base_parity, vlmax);
                    vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vlmax);
                    vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vx, 1, vlmax);
                    vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vx, 0, vlmax);
                    vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vneg, vhalf, mpos, vlmax);
                    vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vx, vodd, modd, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            local = __riscv_vmv_x_s_i32m1_i32(vsum);

            for (; i < count; ++i) {
                int idx = d + i * stride;
                int x = *(values + idx);
                if ((idx & 1) == 0) {
                    local += x;
                } else if (x > 0) {
                    local += x / 2;
                } else {
                    local -= x;
                }
            }
        }

        if (local <= 0) {
            continue;
        }

        picked[chosen_count++] = d;

        if (accumulated + local >= target) {
            accumulated = target;
            break;
        }
        accumulated += local;
    }

    for (int i = chosen_count; i < picked_cap; ++i) {
        picked[i] = -1;
    }

    return accumulated;
}

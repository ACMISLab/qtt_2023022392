/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0598
 * Dataset record id: teacher::codenet_229befd3c0969c28_variant_a::spill_safe_v1
 * sample_id: codenet_229befd3c0969c28_variant_a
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
int select_stride_by_bitcount(const int *input, int length, int stride, int target_ones, int *selected, int selected_cap, int *selected_count)
{
    if (selected_count != 0) {
        *selected_count = 0;
    }
    if (input == 0 || length <= 0 || stride <= 0) {
        return 0;
    }
    if (selected_cap < 0) {
        selected_cap = 0;
    }

    int write_pos = 0;
    int sum = 0;

    for (int i = 0; i < length; i += stride) {
        int value = *(input + i);
        long long abs_value = value;
        if (abs_value < 0) {
            abs_value = -abs_value;
        }

        unsigned int kep = (unsigned int)abs_value;
        int bit[32];
        int bit_len = 0;

        while (kep > 0u && bit_len < 32) {
            bit[bit_len] = (int)(kep % 2u);
            kep /= 2u;
            bit_len++;
        }

        int count = 0;
        for (int j = 0; j < bit_len; ++j) {
            if (bit[j] == 1) {
                count++;
            }
        }

        if (count == target_ones) {
            if (selected != 0 && write_pos < selected_cap) {
                selected[write_pos] = value;
            }
            write_pos++;
            sum += value;
        }
    }

    if (selected_count != 0) {
        *selected_count = write_pos;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_by_bitcount(const int *input, int length, int stride, int target_ones, int *selected, int selected_cap, int *selected_count)
{
    if (selected_count != 0) {
        *selected_count = 0;
    }
    if (input == 0 || length <= 0 || stride <= 0) {
        return 0;
    }
    if (selected_cap < 0) {
        selected_cap = 0;
    }

    int write_pos = 0;
    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int iter = 0; iter < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - iter));
        const int *base = input + (ptrdiff_t)iter * (ptrdiff_t)stride;
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vsgn = __riscv_vsra_vx_i32m1(vvals, 31, vl);
        vint32m1_t vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vvals, vsgn, vl), vsgn, vl);
        vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);

        vuint32m1_t t = __riscv_vsub_vv_u32m1(
            x, __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(x, 1, vl), 0x55555555u, vl), vl);
        vuint32m1_t t2 = __riscv_vadd_vv_u32m1(
            __riscv_vand_vx_u32m1(t, 0x33333333u, vl),
            __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(t, 2, vl), 0x33333333u, vl),
            vl);
        vuint32m1_t t3 = __riscv_vand_vx_u32m1(__riscv_vadd_vv_u32m1(t2, __riscv_vsrl_vx_u32m1(t2, 4, vl), vl), 0x0F0F0F0Fu, vl);
        vuint32m1_t t4 = __riscv_vadd_vv_u32m1(t3, __riscv_vsrl_vx_u32m1(t3, 8, vl), vl);
        vuint32m1_t t5 = __riscv_vadd_vv_u32m1(t4, __riscv_vsrl_vx_u32m1(t4, 16, vl), vl);
        vuint32m1_t vcnt_u = __riscv_vand_vx_u32m1(t5, 0x3Fu, vl);
        vint32m1_t vcnt = __riscv_vreinterpret_v_u32m1_i32m1(vcnt_u);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vcnt, target_ones, vl);
        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, vvals, vl);

        size_t k = __riscv_vcpop_m_b32(m, vl);
        if (k != 0) {
            if (selected != 0 && write_pos < selected_cap) {
                int avail = selected_cap - write_pos;
                int store_k = (int)k;
                if (store_k > avail) {
                    store_k = avail;
                }
                if (store_k > 0) {
                    vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vvals, m, vl);
                    size_t svl = __riscv_vsetvl_e32m1((size_t)store_k);
                    __riscv_vse32_v_i32m1(selected + write_pos, vpacked, svl);
                }
            }
            write_pos += (int)k;
        }

        iter += (int)vl;
    }

    vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vzero, vsum, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    if (selected_count != 0) {
        *selected_count = write_pos;
    }
    return sum;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3187
 * Dataset record id: teacher::codenet_78cd038457cdf65a_simple_seed::grounded_direct_v1
 * sample_id: codenet_78cd038457cdf65a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void compact_nonzero_to_bottom_5cols(int h, const int *restrict table, int *restrict table_out) {
    for (int k = 0; k < h * 5; ++k) {
        table_out[k] = 0;
    }

    for (int j = 0; j < 5; ++j) {
        int index = h - 1;
        for (int i = h - 1; i >= 0; --i) {
            int v = table[i * 5 + j];
            int nz = (v != 0);
            table_out[index * 5 + j] = nz ? v : table_out[index * 5 + j];
            index -= nz;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_to_bottom_5cols(int h, const int *restrict table, int *restrict table_out)
{
    int n = h * 5;
    for (int k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(table_out + k), vz, vl);
        k += (int)vl;
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);

    for (int j = 0; j < 5; ++j) {
        int out = h - 1;
        for (int i = h - 1; i >= 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));

            const int32_t *in_ptr = (const int32_t *)(table + i * 5 + j);
            vint32m1_t v = __riscv_vlse32_v_i32m1(in_ptr, -stride_bytes, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            unsigned long nz = __riscv_vcpop_m_b32(m_nz, vl);

            if (nz) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_nz, vl);
                int32_t *out_ptr = (int32_t *)(table_out + out * 5 + j);
                size_t vl_store = __riscv_vsetvl_e32m1((size_t)nz);
                __riscv_vsse32_v_i32m1(out_ptr, -stride_bytes, packed, vl_store);
                out -= (int)nz;
            }

            i -= (int)vl;
        }
    }
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2857
 * Dataset record id: teacher::codenet_692f5e4bebac2c9a_simple_seed::grounded_direct_v1
 * sample_id: codenet_692f5e4bebac2c9a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void compact_column_nonzero_to_bottom(int *restrict S, int H, int W, int c) {
    int write = H - 1;
    for (int read = H - 1; read >= 0; --read) {
        int read_idx = read * W + c;
        int v = S[read_idx];
        if (v != 0) {
            int write_idx = write * W + c;
            int tmp = S[write_idx];
            S[write_idx] = v;
            S[read_idx] = tmp;
            --write;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_column_nonzero_to_bottom(int *restrict S, int H, int W, int c)
{
    if (H <= 0) return;

    const ptrdiff_t stride_bytes = (ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);

    int read = H;
    int write = H;
    while (read > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)read);
        read -= (int)vl;

        const int32_t *in_ptr = (const int32_t *)(S + (ptrdiff_t)read * (ptrdiff_t)W + c);
        vint32m1_t v = __riscv_vlse32_v_i32m1(in_ptr, stride_bytes, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t nvalid = __riscv_vcpop_m_b32(m_nz, vl);

        if (nvalid) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_nz, vl);
            write -= (int)nvalid;
            size_t vl_out = __riscv_vsetvl_e32m1(nvalid);
            int32_t *out_ptr = (int32_t *)(S + (ptrdiff_t)write * (ptrdiff_t)W + c);
            __riscv_vsse32_v_i32m1(out_ptr, stride_bytes, packed, vl_out);
        }
    }

    int row = 0;
    while (row < write) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(write - row));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        int32_t *out_ptr = (int32_t *)(S + (ptrdiff_t)row * (ptrdiff_t)W + c);
        __riscv_vsse32_v_i32m1(out_ptr, stride_bytes, vzero, vl);
        row += (int)vl;
    }
}

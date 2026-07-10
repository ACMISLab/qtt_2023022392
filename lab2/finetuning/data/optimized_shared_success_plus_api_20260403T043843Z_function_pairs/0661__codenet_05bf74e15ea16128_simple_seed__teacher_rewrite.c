/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0661
 * Dataset record id: teacher::codenet_05bf74e15ea16128_simple_seed::grounded_direct_v1
 * sample_id: codenet_05bf74e15ea16128_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int grow_component_nodes(const int *edge_b, const int *edge_e, int edge_count, int node_count, unsigned char *in_node) {
    int i = 0;
    int node_sz = 0;
    int changed = 1;
    if (edge_count <= 0 || node_count <= 0) return 0;
    while (i < node_count) {
        in_node[i] = 0;
        i++;
    }
    in_node[edge_b[0]] = 1;
    in_node[edge_e[0]] = 1;
    node_sz = 1 + (edge_b[0] != edge_e[0]);
    while (node_sz < node_count && changed) {
        changed = 0;
        for (i = 0; i < edge_count; ++i) {
            int u = edge_b[i];
            int v = edge_e[i];
            if (in_node[u] != in_node[v]) {
                in_node[in_node[u] ? v : u] = 1;
                node_sz++;
                changed = 1;
            }
        }
    }
    return node_sz;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grow_component_nodes(const int *edge_b, const int *edge_e, int edge_count, int node_count, unsigned char *in_node)
{
    int node_sz = 0;
    int changed = 1;

    if (edge_count <= 0 || node_count <= 0) return 0;

    for (int i = 0; i < node_count;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(node_count - i));
        vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)in_node + i, z, vl);
        i += (int)vl;
    }

    int b0 = edge_b[0];
    int e0 = edge_e[0];
    in_node[b0] = 1;
    in_node[e0] = 1;
    node_sz = 1 + (b0 != e0);

    unsigned char *to_add = (unsigned char *)__builtin_alloca((size_t)node_count);

    while (node_sz < node_count && changed) {
        changed = 0;

        for (int i = 0; i < node_count;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(node_count - i));
            vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1((uint8_t *)to_add + i, z, vl);
            i += (int)vl;
        }

        for (int i = 0; i < edge_count;) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(edge_count - i));

            vuint32m4_t vu = __riscv_vle32_v_u32m4((const uint32_t *)(edge_b + i), vl);
            vuint32m4_t vv = __riscv_vle32_v_u32m4((const uint32_t *)(edge_e + i), vl);

            vuint8m1_t inu = __riscv_vluxei32_v_u8m1((const uint8_t *)in_node, vu, vl);
            vuint8m1_t inv = __riscv_vluxei32_v_u8m1((const uint8_t *)in_node, vv, vl);

            vbool8_t diff = __riscv_vmsne_vv_u8m1_b8(inu, inv, vl);
            vbool8_t u_in = __riscv_vmsne_vx_u8m1_b8(inu, 0, vl);

            vuint32m4_t target = __riscv_vmerge_vvm_u32m4(vu, vv, u_in, vl);
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vsuxei32_v_u8m1_m(diff, (uint8_t *)to_add, target, ones, vl);

            i += (int)vl;
        }

        for (int i = 0; i < node_count;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(node_count - i));

            vuint8m1_t vin = __riscv_vle8_v_u8m1((const uint8_t *)in_node + i, vl);
            vuint8m1_t vadd = __riscv_vle8_v_u8m1((const uint8_t *)to_add + i, vl);

            vbool8_t addm = __riscv_vmsne_vx_u8m1_b8(vadd, 0, vl);
            vbool8_t zerom = __riscv_vmseq_vx_u8m1_b8(vin, 0, vl);
            vbool8_t newm = __riscv_vmand_mm_b8(addm, zerom, vl);

            unsigned long new_cnt = __riscv_vcpop_m_b8(newm, vl);
            if (new_cnt) {
                node_sz += (int)new_cnt;
                changed = 1;
                vin = __riscv_vmerge_vxm_u8m1(vin, 1, newm, vl);
                __riscv_vse8_v_u8m1((uint8_t *)in_node + i, vin, vl);
            }
            i += (int)vl;
        }
    }

    return node_sz;
}

(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The class of calls of unknown arity of code of [up] with the code that
   may come to a callee read off the usages of the first rebuilt unit,
   and its statements.

   This file is to be reviewed: [usage_reach_run], [repr_usage_run_upx_nr],
   [usage_run_link], the statements and the example. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresUsageUpProofs.v, which needs no
   review.

   [usage_reach_run F1 T1 b f] is the code read off the usages of the
   facts [F1] and the tables [T1] of the first rebuilt unit at a callee
   [f]: that of the witness of known arity of an allocation that has [f]
   among its usages or has any usage, any code where that witness has any
   source
   (FlambdaReaperUnboxingRefinesClosuresUsageRunSpec.usage_code_known),
   and, for a call of unknown arity ([b] false), that of the witness of
   unknown arity of such an allocation
   (FlambdaReaperUnboxingRefinesClosuresUsageSpec.usage_code). The class
   [repr_usage_run_upx_nr] is [repr_flow_upx_nr] of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v with it in place of
   [flow_reach2 F1 T1]; what is left of an over-application is still read
   off the flow ([rem_reach F1 T1]). The link [usage_run_link] asks that
   every code of [up] that it brings to the callee of a call of unknown
   arity of the unit be in the table.

   The statements ([rebuild_repr_usage_link_refines_cc_statement] and the
   others of that name) are those of
   FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v with the link, the
   class and the link read off the usages. The relation of the two
   rebuilds takes any code read for a callee, given [flow_run] of the run
   of the first rebuilt unit: at each call of [f], the code of the
   closure that [f] holds is in the code read for [f]. The statements of
   FlambdaReaperUnboxingRefinesClosuresUsageRunSpec.v give it of the
   usages, at every callee, and FlambdaReaperFlowProofs.step_rem_used
   gives the code that what is left of an over-application calls in
   [rem_reach]. With the link, [up_unknown_call] allows no call
   (FlambdaReaperUnboxingRefinesClosuresUnknownSpec
   .repr_upx_link_within_up_statement).

   The example ([usage_up_example_statement], [BlockResultExample]): code
   54 reads the field 0 of its parameter and returns it in a block of its
   own, code 56 returns its parameter in a block; the unit calls the
   closure [x60] of 54 directly with the block [x11] of 32 and 5, gives
   the closure [x62] of 56 to [Opaque_identity], calls its result [x16]
   at unknown arity with 1, and exits with a block of the two results.
   With the least tables of the unit and of its first rebuilt unit and
   the rules' [dominated] and [to_unbox], it meets every premise of
   [rebuild_repr_usage_link_refines_cc_statement]: the rules unbox [x11],
   54 is out of the least closed table, and the usages bring to [x16]
   only 56. It is not of [repr_flow_upx_nr]: [x16] has any source, and
   the flow brings 54 to it. (In
   FlambdaReaperUnboxingRefinesClosuresReadSpec.AnySourceCalleeExample,
   whose codes return their integers, the first result of the witness of
   56 has any source, so [rem_reach] brings every code, and the unit is of
   neither class.) *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresUsageSpec
  FlambdaReaperUnboxingRefinesClosuresUsageRunSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaStaticsInScopeSpec FlambdaReaperFixFailsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The class                                                                *)
(* ======================================================================== *)

(* The code read off the usages of [F1] and [T1] at a call of [f], of
   known arity if [known]. *)
Definition usage_reach_run (F1 : facts) (T1 : tables) (known : bool)
    (f : variable) (id : code_id) : bool :=
  usage_code_known F1 T1 (Node_variable f) id
  || negb known && usage_code F1 T1 false (Node_variable f) id.

(* [repr_flow_upx_nr] with the code read off the usages of the first
   rebuilt unit for a callee. *)
Definition repr_usage_run_upx_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  repr_upx_unboxing_nr nr up is_local F T cannot_change code_deps
    dominated to_unbox tcr (usage_reach_run F1 T1) (rem_reach F1 T1) e.

(* Every code of [up] that the usages of [F1] and [T1] bring to the
   callee of a call of unknown arity of [e] is in the table. *)
Definition usage_run_link (up : code_id -> bool) (cannot_change : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  upx_reach_in_table up cannot_change (usage_reach_run F1 T1) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statements of FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v on
   the class read off the usages of the first rebuilt unit, with its link
   checked. *)
Definition rebuild_repr_usage_link_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    usage_run_link up cannot_change
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_usage_link_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    usage_run_link up cannot_change
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_usage_link_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    usage_run_link up cannot_change
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_usage_link_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    usage_run_link up cannot_change
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_usage_link_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    usage_run_link up cannot_change
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_usage_link_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    usage_run_link up cannot_change
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Module BlockResultExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 50 Value (load 0 (Var 40))
       (Let 51 Value (make_block [Var 50]) (return_to 3 [Var 51]))).

Definition code_56 : code :=
  Code [44] 45 7 8 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 52 Value (make_block [Var 44]) (return_to 7 [Var 52])).

(* The call of unknown arity. *)
Definition call_16 : apply_expr :=
  {| ap_callee := Var 16; ap_call_kind := Indirect_unknown_arity;
     ap_args := [int 1]; ap_continuation := 30; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

(* The direct call. *)
Definition call_60 : apply_expr :=
  {| ap_callee := Var 60; ap_call_kind := Direct 54; ap_args := [Var 11];
     ap_continuation := 20; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54; Bind_code 56 code_56]
    (Let 11 Value (make_block [int 32; int 5])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [])
          (Let 62 Value (Closure_of_set 72 [(72, 56)] [])
             (Let 16 Value (Prim (Unary (Opaque_identity Value)) [Var 62])
                (Let_cont_non_recursive 20
                   (Handler [21] (make_handler_metadata [Value])
                      (Let_cont_non_recursive 30
                         (Handler [31] (make_handler_metadata [Value])
                            (Let 32 Value (make_block [Var 21; Var 31])
                               (return_to 1 [Var 32])))
                         (Apply call_16)))
                   (Apply call_60)))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The least closed table. *)
Definition cannot_change : list node := derive_cannot_change facts tables.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables cannot_change true).

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* [dominated] and [to_unbox] of the rules. *)
Definition dominated : list (node * node) := derive_dominated tables.

Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables cannot_change max_unbox_size false.

End BlockResultExample.

(* With the least tables of the unit and of its first rebuilt unit, and
   the rules' [dominated] and [to_unbox], the example meets every premise
   of [rebuild_repr_usage_link_refines_cc_statement] (with no code taken
   to never return and [up] the code 54): the rules unbox [x11], 54 is
   out of the least closed table, and the usages bring 54 neither to
   [x16] nor to what is left of an over-application. [x16] has any source
   in [T1], so that the flow brings 54 to it, and the unit is not of
   [repr_flow_upx_nr]. *)
Definition usage_up_example_statement : Prop :=
  let e := BlockResultExample.unit_expr in
  let F := BlockResultExample.facts in
  let T := BlockResultExample.tables in
  let cc := BlockResultExample.cannot_change in
  let F1 := BlockResultExample.facts1 in
  let T1 := BlockResultExample.tables1 in
  let dom := BlockResultExample.dominated in
  let tu := BlockResultExample.to_unbox in
  let no_local := FlambdaReaperUnboxing.Examples.no_local in
  let code_deps :=
    unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e in
  let up := fun id => Pos.eqb id 54 in
  let nr := fun _ : code_id => false in
  FlambdaReaperLeastSpec.least_solution no_local F T
  ∧ FlambdaReaperLeastSpec.least_solution no_local F1 T1
  ∧ in_flow_fragment e = true
  ∧ check_closed no_local F T = true
  ∧ in_heap_fragment
      (first_rebuild Auto FlambdaReaperUnboxing.Examples.interface e T cc
         true)
    = true
  ∧ check_closed no_local F1 T1 = true
  ∧ check_local_reads_used no_local F1 T1 = true
  ∧ repr_usage_run_upx_nr nr up no_local F T cc code_deps dom tu [] F1 T1 e
    = true
  ∧ usage_run_link up cc F1 T1 e = true
  ∧ check_unboxed_reads F T dom tu = true
  ∧ tu = [Node_variable 11%positive]
  ∧ mem_node (Node_code_id 54%positive) cc = false
  ∧ usage_reach_run F1 T1 false 16%positive 54%positive = false
  ∧ usage_reach_run F1 T1 false 16%positive 56%positive = true
  ∧ rem_reach F1 T1 54%positive = false
  ∧ mem_node (Node_variable 16%positive) (t_any_source T1) = true
  ∧ flow_reach2 F1 T1 false 16%positive 54%positive = true
  ∧ repr_flow_upx_nr nr up no_local F T cc code_deps dom tu [] F1 T1 e
    = false.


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

(* Calls of unknown arity of code that unboxes its parameters, with the
   table of the calling conventions checked: the class
   [repr_flow_upx_nr] of FlambdaReaperUnboxingRefinesClosuresUpSpec.v
   with [check_cc_closed].

   This file is to be reviewed: the example and the statements. The
   proofs are in FlambdaReaperUnboxingRefinesClosuresUnknownProofs.v,
   which needs no review.

   [up_unknown_call] allows a call of unknown arity of [f] if the flow of
   the first rebuilt unit, [flow_reach2 F1 T1 false f], may bring to [f]
   code of [up] that changes its calling convention, and then lets the
   argument given to a parameter that the code unboxes be a name unboxed.
   The statements of FlambdaReaperUnboxingRefinesClosuresUpSpec.v that
   check the table [cannot_change] would hold on the class if every such
   code were in the table: [up_unknown_call] would then allow no call, and
   the class would be [repr_flow_up_nr]. A closed table holds the code
   whose witness of unknown arity has a use in the tables [T] of the unit
   (FlambdaReaperCallingConventionsSpec.cc_code_id_unknown_arity); but
   the statements take for [T1] any table of the first rebuilt unit closed
   under the rules, not the least, and for [dominated] and [to_unbox] any
   that pass [check_unboxed_reads], not those of the rules. With both, the
   link is false, and so are the statements on the class.

   [repr_upx_closed_example_statement] ([UnknownClosedExample]): code 54
   reads the field 0 of its parameter [x40] and returns it, and so does
   code 55 of [x42]. The unit calls the closure [x60] of 54 directly with
   the block [x11] of 32 and 5, then the closure [x61] of 55 at unknown
   arity, at the arity of 55, with [x11], and exits with the sum of the
   two results. The least table [cannot_change] holds 55, whose witness
   of unknown arity is used, and not 54: 54 unboxes [x40]. The table [T1]
   is the least solution of the facts of the first rebuilt unit with [x61]
   given any source: it is closed for those facts, and the flow it gives
   brings 54 to [x61]. [to_unbox] has [x11], and [dominated] is the
   derived one but for the pair of [x11] and [x42]; they pass
   [check_unboxed_reads], while the rules, with the table, unbox nothing.
   The unit meets every premise of
   [rebuild_repr_up_observably_statement] and of
   [rebuild_repr_up_local_statement] with [repr_flow_upx_nr] for
   [repr_flow_up_nr], and is not of [repr_flow_up_nr]; with the least
   [T1], it is of neither class. The unit and its first rebuild exit with
   64; the rebuild in the mode of the fix gives 54 the variable of the
   field of [x11] and leaves [x11], which it no longer binds, as the
   argument of the call of unknown arity: its run goes wrong.

   [rebuild_repr_upx_observably_false_statement],
   [rebuild_repr_upx_local_false_statement] and
   [rebuild_repr_upx_checked_refines_cc_false_statement]: so the
   statements up to observation on the class are false, and so is the
   refinement of the first rebuild with the table checked. Their
   [_with_types] forms are false too, [T] being the least solution: the
   first rebuild with types is the first rebuild, and the rebuild with
   types in the mode of the fix goes wrong alike. The fault is
   in the premises of the statements, not in the compiler, which computes
   the least [T1] and unboxes what its rules give. Whether the statements
   hold with the least [T1], with [dominated] and [to_unbox] as given, is
   not settled: it needs a relation of the flow of the first rebuilt unit
   to that of the unit.

   With the link checked ([upx_link]: every code of [up] that the flow of
   [T1] brings to the callee of a call of unknown arity of the unit is in
   the table, so keeps its calling convention), [up_unknown_call] allows
   no call of the unit, and the class is within [repr_flow_up_nr]
   ([repr_upx_link_within_up_statement]): the statements of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v hold on the class with
   that check ([rebuild_repr_upx_link_refines_cc_statement] and the
   others of that name). The example fails the check with its [T1], and
   passes it with the least ([upx_link_example_statement]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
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
  FlambdaReaperUnboxingRefinesClosuresUpSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaStaticsInScopeSpec FlambdaReaperFixFailsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Module UnknownClosedExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition add (a b : simple) : named :=
  Prim (Binary (Int_arith Standard_tagged_immediate Add)) [a; b].

Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 50 Value (load 0 (Var 40)) (return_to 3 [Var 50])).

Definition code_55 : code :=
  Code [42] 43 5 6 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 51 Value (load 0 (Var 42)) (return_to 5 [Var 51])).

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54; Bind_code 55 code_55]
    (Let 11 Value (make_block [int 32; int 5])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [])
          (Let 61 Value (Closure_of_set 71 [(71, 55)] [])
             (Let_cont_non_recursive 20
                (Handler [21] (make_handler_metadata [Value])
                   (Let_cont_non_recursive 30
                      (Handler [31] (make_handler_metadata [Value])
                         (Let 32 Value (add (Var 21) (Var 31))
                            (return_to 1 [Var 32])))
                      (Apply
                         {| ap_callee := Var 61;
                            ap_call_kind := Indirect_unknown_arity;
                            ap_args := [Var 11]; ap_continuation := 30;
                            ap_exn_continuation := 2;
                            ap_exn_extra_args := [];
                            ap_args_arity := [Singleton Value];
                            ap_return_arity := [Singleton Value] |})))
                (Apply
                   {| ap_callee := Var 60; ap_call_kind := Direct 54;
                      ap_args := [Var 11]; ap_continuation := 20;
                      ap_exn_continuation := 2; ap_exn_extra_args := [];
                      ap_args_arity := [Singleton Value];
                      ap_return_arity := [Singleton Value] |}))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The least closed table. *)
Definition cannot_change : list node := [Node_code_id 55].

(* The derived [dominated] but for the pair of [x11] and [x42]. *)
Definition dominated : list (node * node) :=
  filter (fun '(_, x) => negb (node_eqb x (Node_variable 42)))
    (derive_dominated tables).

Definition to_unbox : list node := [Node_variable 11].

Definition tcr : list node := [].

Definition code_deps : finite_map code_dep :=
  unit_code_deps Auto interface unit_expr.

(* The first rebuilt unit, analysed again. *)
Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables cannot_change true).

(* Those facts with [x61] given any source. *)
Definition facts1_any : FlambdaReaperGraphSpec.facts :=
  Facts (f_alias facts1) (f_use facts1) (f_accessor facts1)
    (f_constructor facts1) (f_argument facts1) (f_parameter facts1)
    (f_propagate facts1) (f_alias_if_any_source facts1)
    (f_any_usage facts1) (Node_variable 61 :: f_any_source facts1)
    (f_any_source_if_used facts1) (f_zero_alloc_source facts1).

(* A table of the first rebuilt unit closed under the rules, not the
   least. *)
Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1_any 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The least table of the first rebuilt unit. *)
Definition tables1_least : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

End UnknownClosedExample.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The example meets the premises of the statements up to observation on
   the class, with the table closed; the flow of [T1] brings 54, which
   changes its calling convention, to the callee [x61] of the call of
   unknown arity, and that of the least table does not; the unit is not
   of [repr_flow_up_nr], and with the least [T1] it is not of the class;
   the rules, with the table, unbox nothing. The unit and its first
   rebuild exit with 64, and the rebuild in the mode of the fix goes
   wrong. *)
Definition repr_upx_closed_example_statement : Prop :=
  let F := UnknownClosedExample.facts in
  let T := UnknownClosedExample.tables in
  let e := UnknownClosedExample.unit_expr in
  let cc := UnknownClosedExample.cannot_change in
  let first := first_rebuild Auto Examples.interface e T cc true in
  let rebuilt :=
    rebuild_unit_unbox_repr_fixed Examples.no_local F T cc
      UnknownClosedExample.code_deps UnknownClosedExample.dominated
      UnknownClosedExample.to_unbox UnknownClosedExample.tcr true e
  in
  check_cc_closed F T cc = true
  ∧ derive_cannot_change F T = cc
  ∧ check_closed Examples.no_local UnknownClosedExample.facts1
      UnknownClosedExample.tables1
    = true
  ∧ check_local_reads_used Examples.no_local UnknownClosedExample.facts1
      UnknownClosedExample.tables1
    = true
  ∧ repr_flow_upx_nr (fun _ => false) (fun id => Pos.eqb id 54)
      Examples.no_local F T cc UnknownClosedExample.code_deps
      UnknownClosedExample.dominated UnknownClosedExample.to_unbox
      UnknownClosedExample.tcr UnknownClosedExample.facts1
      UnknownClosedExample.tables1 e
    = true
  ∧ repr_flow_up_nr (fun _ => false) (fun id => Pos.eqb id 54)
      Examples.no_local F T cc UnknownClosedExample.code_deps
      UnknownClosedExample.dominated UnknownClosedExample.to_unbox
      UnknownClosedExample.tcr UnknownClosedExample.facts1
      UnknownClosedExample.tables1 e
    = false
  ∧ flow_reach2 UnknownClosedExample.facts1 UnknownClosedExample.tables1
      false 61%positive 54%positive
    = true
  ∧ mem_node (Node_code_id 54%positive) cc = false
  ∧ flow_reach2 UnknownClosedExample.facts1
      UnknownClosedExample.tables1_least false 61%positive 54%positive
    = false
  ∧ repr_flow_upx_nr (fun _ => false) (fun id => Pos.eqb id 54)
      Examples.no_local F T cc UnknownClosedExample.code_deps
      UnknownClosedExample.dominated UnknownClosedExample.to_unbox
      UnknownClosedExample.tcr UnknownClosedExample.facts1
      UnknownClosedExample.tables1_least e
    = false
  ∧ check_unboxed_reads F T UnknownClosedExample.dominated
      UnknownClosedExample.to_unbox
    = true
  ∧ derive_to_unbox Examples.no_local F T cc Examples.max_unbox_size false
    = []
  ∧ behaves (State e [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 64%Z)] empty_heap)
  ∧ behaves (State first [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 64%Z)] empty_heap)
  ∧ behaves (State rebuilt [] [] empty_static_env empty_heap no_reads)
      Goes_wrong.

(* So [rebuild_repr_up_observably_statement] with [repr_flow_upx_nr] in
   place of [repr_flow_up_nr] is false. *)
Definition rebuild_repr_upx_observably_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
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
       repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls))
         T1 e
       = true ->
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines_observably e
         (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
            cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* So is [rebuild_repr_up_local_statement] with [repr_flow_upx_nr]. *)
Definition rebuild_repr_upx_local_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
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
       repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls))
         T1 e
       = true ->
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines_observably e
         (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
            cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* And [rebuild_repr_up_refines_cc_statement] with [repr_flow_upx_nr] and
   the table checked. *)
Definition rebuild_repr_upx_checked_refines_cc_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
       (u : unit_interface) (e : expr) (T T1 : tables)
       (cannot_change : list node) (dominated : list (node * node))
       (to_unbox tcr : list node) (preserve_direct_calls : bool)
       (nr up : code_id -> bool),
       is_local_slots_only is_local ->
       in_flow_fragment e = true ->
       check_closed is_local (traverse_unit flag u e) T = true ->
       check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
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
       repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls))
         T1 e
       = true ->
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines
         (first_rebuild flag u e T cannot_change preserve_direct_calls)
         (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
            cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* ======================================================================== *)
(* With types                                                               *)
(* ======================================================================== *)

(* [rebuild_repr_up_with_types_local_statement] with [repr_flow_upx_nr] in
   place of [repr_flow_up_nr] is false. *)
Definition rebuild_repr_upx_with_types_local_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
       (u : unit_interface) (e : expr) (T T1 : tables)
       (cannot_change : list node) (dominated : list (node * node))
       (to_unbox tcr : list node) (preserve_direct_calls : bool)
       (nr up : code_id -> bool),
       FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e)
         T ->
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
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e
            T cannot_change preserve_direct_calls)
       = true ->
       check_closed is_local
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1
       = true ->
       check_local_reads_used is_local
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1
       = true ->
       repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1 e
       = true ->
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines_observably e
         (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types
            is_local (traverse_unit flag u e) T cannot_change
            (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* So is [rebuild_repr_up_with_types_observably_statement]. *)
Definition rebuild_repr_upx_with_types_observably_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
       (u : unit_interface) (e : expr) (T T1 : tables)
       (cannot_change : list node) (dominated : list (node * node))
       (to_unbox tcr : list node) (preserve_direct_calls : bool)
       (nr up : code_id -> bool),
       FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e)
         T ->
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
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e
            T cannot_change preserve_direct_calls)
       = true ->
       check_closed is_local
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1
       = true ->
       check_local_reads_used is_local
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1
       = true ->
       repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1 e
       = true ->
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines_observably e
         (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types
            is_local (traverse_unit flag u e) T cannot_change
            (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* And [rebuild_repr_up_with_types_refines_cc_statement] with
   [repr_flow_upx_nr] and the table checked. *)
Definition rebuild_repr_upx_checked_types_refines_cc_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
       (u : unit_interface) (e : expr) (T T1 : tables)
       (cannot_change : list node) (dominated : list (node * node))
       (to_unbox tcr : list node) (preserve_direct_calls : bool)
       (nr up : code_id -> bool),
       is_local_slots_only is_local ->
       in_flow_fragment e = true ->
       check_closed is_local (traverse_unit flag u e) T = true ->
       check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
       in_heap_fragment
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e
            T cannot_change preserve_direct_calls)
       = true ->
       check_closed is_local
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1
       = true ->
       check_local_reads_used is_local
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1
       = true ->
       repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         (traverse_unit flag u
            (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u
               e T cannot_change preserve_direct_calls))
         T1 e
       = true ->
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls)
         (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types
            is_local (traverse_unit flag u e) T cannot_change
            (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* ======================================================================== *)
(* The class with the link checked                                          *)
(* ======================================================================== *)

(* Every code of [up] that [reach] brings to the callee of a call of
   unknown arity of [e], in its handlers or in the body of its code, is in
   the table [cannot_change]. *)
Definition upx_reach_in_table (up : code_id -> bool)
    (cannot_change : list node) (reach : bool -> variable -> code_id -> bool)
    (e : expr) : bool :=
  forallb
    (fun ap =>
       match ap_callee ap, ap_call_kind ap with
       | Var f, Indirect_unknown_arity =>
         forallb
           (fun '(id, _) =>
              negb (up id && reach false f id)
              || mem_node (Node_code_id id) cannot_change)
           (bound_code_metadata e)
       | _, _ => true
       end)
    (FlambdaReaperFixFailsSpec.calls_of e).

(* The same, the flow read off the facts [F1] and the tables [T1] of the
   first rebuilt unit. *)
Definition upx_link (up : code_id -> bool) (cannot_change : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  upx_reach_in_table up cannot_change (flow_reach2 F1 T1) e.

(* With the link checked, the class is within [repr_up_unboxing_nr]. *)
Definition repr_upx_link_within_up_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    upx_reach_in_table up cannot_change reach e = true ->
    repr_upx_unboxing_nr nr up is_local F T cannot_change code_deps
      dominated to_unbox tcr reach rem e
    = true ->
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr reach rem e
    = true.

(* The statements of FlambdaReaperUnboxingRefinesClosuresUpSpec.v on the
   class, with the link checked. *)
Definition rebuild_repr_upx_link_refines_cc_statement : Prop :=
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    upx_link up cannot_change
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

Definition rebuild_repr_upx_link_observably_statement : Prop :=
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    upx_link up cannot_change
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_link_local_statement : Prop :=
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    upx_link up cannot_change
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_link_with_types_refines_cc_statement : Prop :=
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    upx_link up cannot_change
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

Definition rebuild_repr_upx_link_with_types_local_statement : Prop :=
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    upx_link up cannot_change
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

Definition rebuild_repr_upx_link_with_types_observably_statement : Prop :=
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    upx_link up cannot_change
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

(* The example fails the check with its table [T1], and passes it with the
   least. *)
Definition upx_link_example_statement : Prop :=
  upx_link (fun id => Pos.eqb id 54) UnknownClosedExample.cannot_change
    UnknownClosedExample.facts1 UnknownClosedExample.tables1
    UnknownClosedExample.unit_expr
  = false
  ∧ upx_link (fun id => Pos.eqb id 54) UnknownClosedExample.cannot_change
      UnknownClosedExample.facts1 UnknownClosedExample.tables1_least
      UnknownClosedExample.unit_expr
    = true.

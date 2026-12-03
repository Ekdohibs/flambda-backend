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

(* The link of FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v
   ([upx_reach_in_table], [upx_link]): what it is on the class
   [repr_flow_upx_nr], what the tables of the unit give of it, and the
   statements of that file with an inclusion of flows in its place.

   This file is to be reviewed: the example and the statements. The
   proofs are in FlambdaReaperUnboxingRefinesClosuresLinkProofs.v, which
   needs no review.

   Round cf10 proved the statements of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v on the class
   [repr_flow_upx_nr] with the link checked: every code of [up] that the
   flow of the first rebuilt unit brings to the callee of a call of
   unknown arity of the unit is in the table [cannot_change]. With the
   link, [up_unknown_call] allows no call, and the class is within
   [repr_flow_up_nr]. The converse holds of every unit of
   [repr_up_unboxing_nr], for any flow ([repr_up_link_statement]): a call
   of unknown arity of that fragment is of [repr_call_o] and enters no
   code of [up] ([avoids_up]: no code of [up] that the flow brings to its
   callee), since a call of [up_call], [up_wraps_call] or
   [keeps_wraps_call] has a known arity
   (FlambdaReaperRebuildSpec.kind_calls). So on the class the link is the
   fragment without [up_unknown_call] ([repr_upx_link_iff_up_statement],
   [repr_flow_upx_link_iff_statement]): for the compiler's case (the
   least tables [T] and [T1], the least closed table, [dominated] and
   [to_unbox] of the rules), the link is that no call of unknown arity of
   a unit of the class is of [up_unknown_call].

   What the tables [T] of the unit give, at a call of unknown arity of a
   callee [f] outside code, or in code whose code id has any usage in [T]
   ([live_calls]): if [f] has no any source, every code that names the
   call witness of unknown arity of a source of [f] is in every closed
   table ([unknown_source_in_table_statement]: the witness of the call is
   used, so the node that reads the call witness of [f], and so the
   witness of each source, to which the rules alias that node; the rule
   [cc_code_id_unknown_arity] then concludes); if [f] has any source,
   every argument of the first group of the call has any usage
   ([unknown_any_source_escapes_statement]). The premise that the call is
   live is needed ([link_dead_call_example_statement], [LinkDeadCallExample]: a
   call in code that no call enters, the facts of whose body are under its
   code id; the link read off the tables of the unit fails there, while
   the first rebuild deletes that code and the link read off its least
   tables holds).

   So the link holds where the flow of the first rebuilt unit brings to
   the callee of a call of unknown arity only code that [T] brings there
   through a source whose call witness of unknown arity names it, at a
   live call whose callee has no any source ([unknown_flow_within],
   [upx_link_within_statement]); the statements with the link hold with
   that inclusion and the table checked in its place
   ([rebuild_repr_upx_within_refines_cc_statement] and the others of that
   name). On the class the inclusion holds only where the link does: a
   code of [up] that the inclusion lets [T1] bring to a callee is in the
   table. The counterexample of round cf10 fails the inclusion with its
   table [T1] (closed, not least) and passes it with the least
   ([unknown_flow_within_example_statement]).

   Not proved: the inclusion for the least tables. What is expected, and
   not proved: a code [W] that a call of [up_unknown_call] names returns
   and changes its calling convention, so it is entered by a call of
   known arity of the unit (one of unknown arity would put it in the
   table), which the fragment allows only as [up_call] or [up_wraps_call]:
   [W] unboxes a parameter, and the call of unknown arity gives there a
   name the rules unbox. Where [f] had any source in [T], that name would
   escape; where [T] brought [W] to [f] at a live call, [W] would be in
   the table. A unit of [up_unknown_call] would so need the first rebuild
   to bring to [f] a flow that the unit does not have, or the call to be
   in code that no call enters and that the first rebuild keeps; no such
   rebuild is known. The proof needs a relation of the facts of the first
   rebuilt unit to those of the unit (it deletes code, parameters and
   [Let]s, and adds wrappers), or the soundness of [T] on the run of the
   unit and the refinement of the unit by its first rebuild. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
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
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec
  FlambdaStaticsInScopeSpec FlambdaReaperFixFailsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* A unit of [repr_up_unboxing_nr] passes the link, for any flow. *)
Definition repr_up_link_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr reach rem e
    = true ->
    upx_reach_in_table up cannot_change reach e = true.

(* On the class, the link holds exactly of the units of
   [repr_up_unboxing_nr]. *)
Definition repr_upx_link_iff_up_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_upx_unboxing_nr nr up is_local F T cannot_change code_deps
      dominated to_unbox tcr reach rem e
    = true ->
    upx_reach_in_table up cannot_change reach e = true
    <-> repr_up_unboxing_nr nr up is_local F T cannot_change code_deps
          dominated to_unbox tcr reach rem e
        = true.

(* The same with the flow of the first rebuilt unit: on
   [repr_flow_upx_nr], [upx_link] holds exactly of the units of
   [repr_flow_up_nr]. *)
Definition repr_flow_upx_link_iff_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (F1 : facts) (T1 : tables) (e : expr),
    repr_flow_upx_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr F1 T1 e
    = true ->
    upx_link up cannot_change F1 T1 e = true
    <-> repr_flow_up_nr nr up is_local F T cannot_change code_deps dominated
          to_unbox tcr F1 T1 e
        = true.

(* ======================================================================== *)
(* The calls of unknown arity and the table                                 *)
(* ======================================================================== *)

(* The calls of [e] outside code, and in the code that [used] holds. *)
Fixpoint live_calls (used : code_id -> bool) (e : expr) : list apply_expr :=
  match e with
  | Let _ _ _ body => live_calls used body
  | Let_static bindings body =>
    flat_map (binding_live_calls used) bindings ++ live_calls used body
  | Let_cont_non_recursive _ h body =>
    handler_live_calls used h ++ live_calls used body
  | Let_cont_recursive handlers body =>
    flat_map (fun '(_, h) => handler_live_calls used h) handlers
    ++ live_calls used body
  | Apply ap => [ap]
  | Apply_cont _ | Switch _ _ | Invalid => []
  end
with handler_live_calls (used : code_id -> bool) (h : continuation_handler)
    : list apply_expr :=
  match h with
  | Handler _ _ handler => live_calls used handler
  end
with binding_live_calls (used : code_id -> bool) (binding : static_binding)
    : list apply_expr :=
  match binding with
  | Bind_code id (Code _ _ _ _ _ body) =>
    if used id then live_calls used body else []
  | Bind_deleted_code _ | Bind_symbol _ _ => []
  end.

(* A code that the tables [T] of the unit bring to the callee [f] of a
   call of unknown arity, through a source [a] of [f] whose call witness
   of unknown arity names the code, is in every closed table
   [cannot_change], where the call is outside code or in code whose code
   id has any usage in [T], and [f] has no any source. *)
Definition unknown_source_in_table_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (ap : apply_expr) (f : variable)
    (a : node) (id : code_id),
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    mem_pair (Node_variable f) a (t_sources T) = true ->
    mem_node (Node_variable f) (t_any_source T) = false ->
    alloc_unknown_code (traverse_unit flag u e) a id = true ->
    mem_node (Node_code_id id) cannot_change = true.

(* Where the callee [f] of such a call has any source in [T], an argument
   [s] of its first group has any usage: it escapes. *)
Definition unknown_any_source_escapes_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (ap : apply_expr)
    (f : variable) (s : simple),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    mem_node (Node_variable f) (t_any_source T) = true ->
    s ∈ hd []
          (at_least_one_group
             (group_by_parameter (ap_args_arity ap) (ap_args ap))) ->
    mem_node (node_of_simple s) (t_any_usage T) = true.

(* ======================================================================== *)
(* A call in code that no call enters                                       *)
(* ======================================================================== *)

(* Code 56, which no call enters, makes the closure [x65] of code 57 and
   calls it at unknown arity; the unit exits with 3. *)
Module LinkDeadCallExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition call : apply_expr :=
  {| ap_callee := Var 65; ap_call_kind := Indirect_unknown_arity;
     ap_args := [Var 44]; ap_continuation := 7; ap_exn_continuation := 8;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition code_56 : code :=
  Code [44] 45 7 8 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 65 Value (Closure_of_set 75 [(75, 57)] []) (Apply call)).

Definition code_57 : code :=
  Code [48] 49 11 12 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 11 [int 7]).

Definition unit_expr : expr :=
  Let_static [Bind_code 56 code_56; Bind_code 57 code_57]
    (return_to 1 [int 3]).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The least closed table. *)
Definition cannot_change : list node := derive_cannot_change facts tables.

(* The first rebuilt unit, analysed again, and its least tables. *)
Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables cannot_change true).

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

End LinkDeadCallExample.

(* The premise that the call is live is needed: with the least tables [T]
   of [LinkDeadCallExample], the source of [x65] is its allocation, whose call
   witness of unknown arity names 57, and the least closed table is empty:
   the facts of the body of 56 that use the witness of the call are under
   the code id of 56, which has no usage. So the link read off the tables
   of the unit fails. The first rebuild deletes 56 and 57, and the link
   read off its least tables holds. *)
Definition link_dead_call_example_statement : Prop :=
  let e := LinkDeadCallExample.unit_expr in
  let F := LinkDeadCallExample.facts in
  let T := LinkDeadCallExample.tables in
  let cc := LinkDeadCallExample.cannot_change in
  let F1 := LinkDeadCallExample.facts1 in
  let T1 := LinkDeadCallExample.tables1 in
  let x65 := Node_variable 65%positive in
  FlambdaReaperLeastSpec.least_solution Examples.no_local F T
  ∧ FlambdaReaperLeastSpec.least_solution Examples.no_local F1 T1
  ∧ in_flow_fragment e = true
  ∧ check_cc_closed F T cc = true
  ∧ LinkDeadCallExample.call ∈ FlambdaReaperFixFailsSpec.calls_of e
  ∧ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e = []
  ∧ mem_pair x65 x65 (t_sources T) = true
  ∧ mem_node x65 (t_any_source T) = false
  ∧ alloc_unknown_code F x65 57%positive = true
  ∧ mem_node (Node_code_id 57%positive) cc = false
  ∧ upx_link (fun id => Pos.eqb id 57%positive) cc F T e = false
  ∧ flow_reach2 F1 T1 false 65%positive 57%positive = false
  ∧ upx_link (fun id => Pos.eqb id 57%positive) cc F1 T1 e = true.

(* ======================================================================== *)
(* The link from an inclusion of the flows                                  *)
(* ======================================================================== *)

(* The flow of the first rebuilt unit ([F1], [T1]) brings to the callee
   [f] of a call of unknown arity of [e] only code of [up] of the unit
   that the tables [T] of the unit bring there through a source of [f]
   whose call witness of unknown arity names it, [f] having no any source
   in [T], the call being outside code or in code whose code id has any
   usage in [T]. *)
Definition unknown_flow_within (up : code_id -> bool) (F1 : facts)
    (T1 : tables) (F : facts) (T : tables) (e : expr) : Prop :=
  ∀ (ap : apply_expr) (f : variable) (id : code_id) (md : code_metadata),
    ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    (id, md) ∈ bound_code_metadata e ->
    up id = true ->
    flow_reach2 F1 T1 false f id = true ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
    ∧ mem_node (Node_variable f) (t_any_source T) = false
    ∧ ∃ a : node,
        mem_pair (Node_variable f) a (t_sources T) = true
        ∧ alloc_unknown_code F a id = true.

(* With that inclusion, the link holds for every closed table
   [cannot_change]. *)
Definition upx_link_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (up : code_id -> bool) (F1 : facts),
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    unknown_flow_within up F1 T1 (traverse_unit flag u e) T e ->
    upx_link up cannot_change F1 T1 e = true.

(* So the statements of FlambdaReaperUnboxingRefinesClosuresUpSpec.v hold
   on the class [repr_flow_upx_nr] where the first rebuild brings no new
   code of [up] to the callees of the calls of unknown arity: the
   statements of FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v with
   the link, with [unknown_flow_within] and the table checked in its
   place. *)
Definition rebuild_repr_upx_within_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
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
    unknown_flow_within up
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 (traverse_unit flag u e) T e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_within_observably_statement : Prop :=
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
    unknown_flow_within up
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 (traverse_unit flag u e) T e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_within_local_statement : Prop :=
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
    unknown_flow_within up
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 (traverse_unit flag u e) T e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_within_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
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
    unknown_flow_within up
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 (traverse_unit flag u e) T e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_upx_within_with_types_local_statement : Prop :=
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
    unknown_flow_within up
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 (traverse_unit flag u e) T e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_upx_within_with_types_observably_statement : Prop :=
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
    unknown_flow_within up
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 (traverse_unit flag u e) T e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* The counterexample of round cf10 ([UnknownClosedExample]) fails the
   inclusion with its table [T1], which brings 54 to the callee [x61] of
   the call of unknown arity while [T] brings there only 55, and passes it
   with the least table of the first rebuilt unit. *)
Definition unknown_flow_within_example_statement : Prop :=
  ~ unknown_flow_within (fun id => Pos.eqb id 54)
      UnknownClosedExample.facts1 UnknownClosedExample.tables1
      UnknownClosedExample.facts UnknownClosedExample.tables
      UnknownClosedExample.unit_expr
  ∧ unknown_flow_within (fun id => Pos.eqb id 54)
      UnknownClosedExample.facts1 UnknownClosedExample.tables1_least
      UnknownClosedExample.facts UnknownClosedExample.tables
      UnknownClosedExample.unit_expr.

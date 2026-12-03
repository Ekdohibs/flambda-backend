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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresUpSpec.v.

   The relation of the two rebuilds is built in
   FlambdaReaperUnboxingRefinesClosuresProofs.v, by induction on a unit of
   the fragment ([rebuild_repr_up_modes_with_refines_cc]): a direct call
   of code of [up] that returns through a wrapper of each rebuild
   ([up_wraps_rebuilt]) is related as
   FlambdaReaperUnboxingRefinesClosuresSimProofs.rr_call_wraps relates
   it, the second run giving the code the variables of the fields of its
   arguments, as a call without a wrapper ([up_call_rebuilt]); the two
   wrappers are made by the same test, as for a call of code that keeps
   its parameters ([wraps_rebuilt]). A direct call of code that keeps
   its calling convention through wrappers ([keeps_wraps_rebuilt]) is
   related so too: the first rebuild makes its wrapper from the mask of
   the continuation, the second from its decisions, of which the mask is
   read; with types, what the parameters of the second state holds where
   what those of the first state does
   (FlambdaReaperUnboxingRefinesClosuresProofs.wrapper_cont_stated, for
   the values of the kinds of the parameters, which
   FlambdaReaperUnboxingRefinesClosuresSimProofs.wrap_ok now gives). The
   fragment of FlambdaReaperUnboxingRefinesClosuresParamsSpec.v is within
   it ([repr_params_within_up_unit]). The statements up to observation
   compose the first with the refinements of the change of calling
   conventions, the flow of the first rebuilt unit as
   FlambdaReaperUnboxingRefinesClosuresOverProofs.first_flow_o has it.

   The class with calls of unknown arity of code of [up] holds the
   fragment ([g_within_g]: [repr_expr_g] is monotone in its calls); its
   counterexample is computed, its runs by [behaves] and
   FlambdaSemanticsProofs.behaviour_unique. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresOverSpec
  FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperUnboxingRefinesClosuresParamsSpec
  FlambdaReaperUnboxingRefinesClosuresUpSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaReaperUnboxingRefinesClosuresOverProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperFlowProofs
  FlambdaReaperTypes FlambdaReaperTypesSpec FlambdaReaperTypesProofs
  FlambdaSemanticsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module RCP.
  Import FlambdaReaperUnboxingRefinesClosuresProofs.
  Abbreviation repr_params_within_up_unit :=
    repr_params_within_up_unit (only parsing).
  Abbreviation rebuild_repr_up_modes_with_refines_cc :=
    rebuild_repr_up_modes_with_refines_cc (only parsing).
  Abbreviation no_local_slots := no_local_slots (only parsing).
End RCP.
Module ROP.
  Import FlambdaReaperUnboxingRefinesClosuresOverProofs.
  Abbreviation first_flow_o := first_flow_o (only parsing).
End ROP.
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation rebuild_cc_with_types_refines_observably_local :=
    rebuild_cc_with_types_refines_observably_local (only parsing).
End TP.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem repr_up_holds_params : repr_up_holds_params_statement.
Proof.
  intros nr up is_local F T cannot_change code_deps dominated to_unbox tcr
    reach rem e.
  exact (RCP.repr_params_within_up_unit nr up is_local F T cannot_change
           code_deps dominated to_unbox tcr reach rem e).
Qed.

Theorem rebuild_repr_up_refines_cc :
  rebuild_repr_up_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (RCP.rebuild_repr_up_modes_with_refines_cc None flag is_local u e
           T cannot_change dominated to_unbox tcr pdc nr
           (flow_reach2
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))
              T1)
           up Hslots Hfrag Hclosed Hrepr Hcheck
           (ROP.first_flow_o flag is_local u _ T1 Hslots Hfrag1 Hclosed1
              Hlrs1)).
Qed.

Theorem rebuild_repr_up_local : rebuild_repr_up_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_up_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox tcr pdc nr up Hslots Hfrag
              Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck)).
Qed.

Theorem rebuild_repr_up_observably :
  rebuild_repr_up_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_up_local flag is_local u e T T1 cannot_change
           dominated to_unbox tcr pdc nr up Hslots Hfrag Hany Hrk Hwf Hone
           Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck).
Qed.

Theorem rebuild_repr_up_with_types_refines_cc :
  rebuild_repr_up_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (RCP.rebuild_repr_up_modes_with_refines_cc
           (FlambdaReaperTypes.subkinds_of_context
              (FlambdaReaperTypes.plain_context is_local
                 (traverse_unit flag u e) T [])
              (unit_code_deps flag u e) e)
           flag is_local u e T cannot_change dominated to_unbox tcr b nr
           (flow_reach2
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cannot_change b))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cannot_change b))
              T1)
           up Hslots Hfrag Hclosed Hrepr Hcheck
           (ROP.first_flow_o flag is_local u _ T1 Hslots Hfrag1 Hclosed1
              Hlrs1)).
Qed.

Theorem rebuild_repr_up_with_types_local :
  rebuild_repr_up_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    Hleast Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc
    Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (refines_observably_refines _ _ _
           (TP.rebuild_cc_with_types_refines_observably_local
              flag is_local u e T [] cannot_change b Hleast Hslots Hfrag Hany
              Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_up_with_types_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox tcr b nr up Hslots Hfrag Hclosed
              Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck)).
Qed.

Theorem rebuild_repr_up_with_types_observably :
  rebuild_repr_up_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    Hleast Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc
    Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_up_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox tcr b nr up Hleast Hslots Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck).
Qed.

(* ======================================================================== *)
(* Calls of unknown arity of code of [up]                                   *)
(* ======================================================================== *)

(* [repr_expr_g] is monotone in its test of calls. *)
Section WithinG.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).
Variable my_closures : finite_map variable.
Variable nr : code_id -> bool.
Variable up : code_id -> bool.
Variables callp callp' :
  finite_map (list decision * bool) -> apply_expr -> bool.
Hypothesis callp_wider :
  ∀ C ap, callp C ap = true -> callp' C ap = true.

Abbreviation g_expr cp kinds C e :=
  (repr_expr_g F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up cp kinds C e).

Lemma code_within_gg (id : code_id) (c : code) :
  (∀ kinds C, g_expr callp kinds C (code_body c) = true ->
     g_expr callp' kinds C (code_body c) = true) ->
  repr_code_g F sol cannot_change code_deps unit_code_ids codes unboxed
    changed my_closures nr up callp id c
  = true ->
  repr_code_g F sol cannot_change code_deps unit_code_ids codes unboxed
    changed my_closures nr up callp' id c
  = true.
Proof.
  intros IH H. destruct c as [params mc ret exn md body].
  cbn [repr_code_g code_body] in *.
  apply andb_true_iff in H as [H Hlive]. rewrite Hlive, andb_true_r.
  apply andb_true_iff in H as [Hpre Hch]. rewrite Hpre. cbn [andb].
  destruct (code_change_u sol cannot_change code_deps unit_code_ids unboxed
              id md).
  - destruct (lookup id code_deps) as [cd | ];
      [ | rewrite andb_false_r in Hch; discriminate Hch ].
    cbv zeta in *.
    apply andb_true_iff in Hch as [Htup Hch]. rewrite Htup. cbn [andb].
    apply andb_true_iff in Hch as [Hdec Hbody]. rewrite Hdec. cbn [andb].
    exact (IH _ _ Hbody).
  - apply andb_true_iff in Hch as [Hch Hbody]. rewrite Hch. cbn [andb].
    exact (IH _ _ Hbody).
Qed.

Lemma g_within_g :
  (∀ e : expr, ∀ kinds C,
     g_expr callp kinds C e = true -> g_expr callp' kinds C e = true)
  ∧ (∀ h : continuation_handler, ∀ kinds C ds,
       repr_handler_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp kinds C ds h
       = true ->
       repr_handler_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp' kinds C ds h
       = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH kinds C H.
    cbn [repr_expr_g] in *.
    apply andb_true_iff in H as [Hh Hb].
    rewrite Hh, (IH _ _ Hb). reflexivity.
  - (* Let_static *)
    intros bindings body IHcode IH kinds C H.
    cbn [repr_expr_g] in *.
    apply andb_true_iff in H as [Hbs Hb].
    rewrite (IH _ _ Hb), andb_true_r.
    rewrite forallb_forall in Hbs |- *. intros b Hin.
    specialize (Hbs b Hin).
    destruct b as [id c | id | s const];
      cbn [repr_binding_g] in *; [ | reflexivity | exact Hbs ].
    exact (code_within_gg id c (IHcode id c Hin) Hbs).
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH kinds C H.
    cbn [repr_expr_g] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hh Hb].
    apply andb_true_iff. split; [ exact (IHh _ _ _ Hh) | exact (IH _ _ Hb) ].
  - (* Let_cont_recursive *)
    intros handlers body IHh IH kinds C H.
    cbn [repr_expr_g] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hhs Hb].
    rewrite (IH _ _ Hb), andb_true_r.
    rewrite forallb_forall in Hhs |- *. intros [k h] Hin.
    exact (IHh k h Hin _ _ _ (Hhs _ Hin)).
  - (* Apply *)
    intros ap kinds C H. cbn [repr_expr_g] in *.
    exact (callp_wider C ap H).
  - (* Apply_cont *)
    intros ac kinds C H. exact H.
  - (* Switch *)
    intros scrutinee arms kinds C H. exact H.
  - (* Invalid *)
    intros kinds C _. reflexivity.
  - (* Handler *)
    intros params md handler IH kinds C ds H.
    cbn [repr_handler_g] in *.
    apply andb_true_iff in H as [H Hb]. rewrite H. cbn [andb].
    exact (IH _ _ Hb).
Qed.

End WithinG.

Theorem repr_upx_holds_up : repr_upx_holds_up_statement.
Proof.
  intros nr up is_local F T cannot_change code_deps dominated to_unbox tcr
    reach rem e.
  unfold repr_up_unboxing_nr, repr_upx_unboxing_nr. cbv zeta. intros H.
  apply andb_true_iff in H as [H Huses]. rewrite Huses, andb_true_r.
  refine (proj1 (g_within_g _ _ _ _ _ _ _ _ _ _ up _ _ _) e [] [] H).
  intros C ap Hc. unfold repr_call_ux. rewrite Hc. reflexivity.
Qed.

Import FlambdaReaperUnboxing.Examples UnknownArityExample.

(* The first rebuild of the example exits with 32. *)
Lemma upx_first_exits :
  behaves
    (State (first_rebuild Auto interface unit_expr tables [] true) [] []
       empty_static_env empty_heap no_reads)
    (Exits 1%positive [Value_const (Tagged_immediate 32%Z)] empty_heap).
Proof. exists 30; try exists no_reads; vm_compute; reflexivity. Qed.

(* The rebuild in the mode of the fix goes wrong. *)
Lemma upx_rebuilt_wrong :
  behaves
    (State
       (rebuild_unit_unbox_repr_fixed no_local
          (traverse_unit Auto interface unit_expr) tables []
          (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
          true unit_expr)
       [] [] empty_static_env empty_heap no_reads)
    Goes_wrong.
Proof. exists 30; try exists no_reads; vm_compute; reflexivity. Qed.

Lemma upx_not_refines :
  ~ program_refines (first_rebuild Auto interface unit_expr tables [] true)
      (rebuild_unit_unbox_repr_fixed no_local
         (traverse_unit Auto interface unit_expr) tables []
         (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
         true unit_expr).
Proof.
  intros [Hexit _].
  pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _
                (Hexit _ _ _ upx_first_exits) upx_rebuilt_wrong) as Heq.
  discriminate Heq.
Qed.

Theorem repr_upx_example : repr_upx_example_statement.
Proof.
  unfold repr_upx_example_statement. cbv zeta.
  do 11 (split; [ vm_compute; reflexivity | ]).
  split; [ exists 30; try exists no_reads; vm_compute; reflexivity | ].
  split; [ exact upx_first_exits | ].
  split; [ exact upx_rebuilt_wrong | exact upx_not_refines ].
Qed.

Theorem rebuild_repr_upx_refines_cc_false :
  rebuild_repr_upx_refines_cc_false_statement.
Proof.
  intros H. apply upx_not_refines.
  apply (H Auto no_local interface unit_expr tables tables1 [] dominated
           to_unbox tcr true (fun _ => false) (fun id => Pos.eqb id 54));
    [ exact RCP.no_local_slots | .. ]; vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* A call of code that keeps its calling convention through wrappers        *)
(* ======================================================================== *)

Import KeepsWrapsExample.

(* The example is an instance of the statements: the computed premises,
   the first rebuild and the rebuild rewritten into their computed
   forms. *)
Theorem repr_keeps_example : repr_keeps_example_statement.
Proof.
  assert (Hfirst : first_rebuild Auto interface unit_expr tables
                     cannot_change true
                   = first_rebuilt)
    by (vm_compute; reflexivity).
  assert (Hrebuilt : rebuild_unit_unbox_repr_fixed no_local
                       (traverse_unit Auto interface unit_expr) tables
                       cannot_change (unit_code_deps Auto interface unit_expr)
                       dominated to_unbox tcr true unit_expr
                     = rebuilt)
    by (vm_compute; reflexivity).
  assert (Hrepr : repr_flow_up_nr (fun _ => false) (fun _ => false) no_local
                    (traverse_unit Auto interface unit_expr) tables
                    cannot_change (unit_code_deps Auto interface unit_expr)
                    dominated to_unbox tcr
                    (traverse_unit Auto interface
                       (first_rebuild Auto interface unit_expr tables
                          cannot_change true))
                    tables1 unit_expr
                  = true).
  { rewrite Hfirst. vm_compute. reflexivity. }
  assert (Hcc : program_refines
                  (first_rebuild Auto interface unit_expr tables
                     cannot_change true)
                  (rebuild_unit_unbox_repr_fixed no_local
                     (traverse_unit Auto interface unit_expr) tables
                     cannot_change (unit_code_deps Auto interface unit_expr)
                     dominated to_unbox tcr true unit_expr)).
  { apply (rebuild_repr_up_refines_cc Auto no_local interface unit_expr
             tables tables1 cannot_change dominated to_unbox tcr true
             (fun _ => false) (fun _ => false));
      [ exact RCP.no_local_slots | | | | | | exact Hrepr | ];
      vm_compute; reflexivity. }
  assert (Hobs : program_refines_observably unit_expr rebuilt).
  { rewrite <- Hrebuilt.
    apply (rebuild_repr_up_observably Auto no_local interface unit_expr
             tables tables1 cannot_change dominated to_unbox tcr true
             (fun _ => false) (fun _ => false));
      try exact Hrepr; try (vm_compute; reflexivity).
    - exact RCP.no_local_slots.
    - left. intros f. reflexivity. }
  rewrite Hfirst, Hrebuilt in Hcc.
  do 9 (split; [ vm_compute; reflexivity | ]).
  split; [ exact Hcc | exact Hobs ].
Qed.

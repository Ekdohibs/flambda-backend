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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v: the
   example is computed, its runs by [behaves] and
   FlambdaSemanticsProofs.behaviour_unique; each statement is refuted by
   the example, its premises computed on the goals.

   With the link checked, [up_unknown_call] allows no call of the unit
   ([up_unknown_call_false]: a code of the table does not change its
   calling convention), so that the calls of the class are those of
   [repr_call_u]; [repr_expr_g] is monotone in its calls on the calls of
   its term ([g_within_calls], after
   FlambdaReaperUnboxingRefinesClosuresUpProofs.g_within_g), and the
   statements with the link are those of
   FlambdaReaperUnboxingRefinesClosuresUpProofs.v. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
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
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaSemanticsProofs FlambdaReaperLeastProofs FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperFixFailsSpec FlambdaReaperFlowProofs
  FlambdaReaperUnboxingRefinesClosuresUpProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module RCP.
  Import FlambdaReaperUnboxingRefinesClosuresProofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End RCP.

Import FlambdaReaperUnboxing.Examples UnknownClosedExample.

(* The unit exits with 64. *)
Lemma closed_unit_exits :
  behaves (State unit_expr [] [] empty_static_env empty_heap no_reads)
    (Exits 1%positive [Value_const (Tagged_immediate 64%Z)] empty_heap).
Proof. exists 40; exists no_reads; vm_compute; reflexivity. Qed.

(* So does its first rebuild. *)
Lemma closed_first_exits :
  behaves
    (State (first_rebuild Auto interface unit_expr tables cannot_change true)
       [] [] empty_static_env empty_heap no_reads)
    (Exits 1%positive [Value_const (Tagged_immediate 64%Z)] empty_heap).
Proof. exists 40; exists no_reads; vm_compute; reflexivity. Qed.

(* The rebuild in the mode of the fix goes wrong. *)
Lemma closed_rebuilt_wrong :
  behaves
    (State
       (rebuild_unit_unbox_repr_fixed no_local
          (traverse_unit Auto interface unit_expr) tables cannot_change
          (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
          true unit_expr)
       [] [] empty_static_env empty_heap no_reads)
    Goes_wrong.
Proof. exists 40; vm_compute; reflexivity. Qed.

Lemma closed_not_observably :
  ~ program_refines_observably unit_expr
      (rebuild_unit_unbox_repr_fixed no_local
         (traverse_unit Auto interface unit_expr) tables cannot_change
         (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
         true unit_expr).
Proof.
  intros [_ [_ Hwrong]].
  pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _
                closed_unit_exits (Hwrong closed_rebuilt_wrong)) as Heq.
  discriminate Heq.
Qed.

Lemma closed_not_refines :
  ~ program_refines
      (first_rebuild Auto interface unit_expr tables cannot_change true)
      (rebuild_unit_unbox_repr_fixed no_local
         (traverse_unit Auto interface unit_expr) tables cannot_change
         (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
         true unit_expr).
Proof.
  intros [Hexit _].
  pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _
                (Hexit _ _ _ closed_first_exits) closed_rebuilt_wrong)
    as Heq.
  discriminate Heq.
Qed.

(* The unit is of the class, with the table [T1] that is not the
   least. *)
Lemma closed_repr_upx :
  repr_flow_upx_nr (fun _ => false) (fun id => Pos.eqb id 54) no_local
    (traverse_unit Auto interface unit_expr) tables cannot_change
    (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
    (traverse_unit Auto interface
       (first_rebuild Auto interface unit_expr tables cannot_change true))
    tables1 unit_expr
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem repr_upx_closed_example : repr_upx_closed_example_statement.
Proof.
  unfold repr_upx_closed_example_statement. cbv zeta.
  do 4 (split; [ vm_compute; reflexivity | ]).
  split; [ exact closed_repr_upx | ].
  do 7 (split; [ vm_compute; reflexivity | ]).
  split; [ exact closed_unit_exits | ].
  split; [ exact closed_first_exits | exact closed_rebuilt_wrong ].
Qed.

Theorem rebuild_repr_upx_observably_false :
  rebuild_repr_upx_observably_false_statement.
Proof.
  intros H. apply closed_not_observably.
  apply (H Auto no_local interface unit_expr tables tables1 cannot_change
           dominated to_unbox tcr true (fun _ => false)
           (fun id => Pos.eqb id 54));
    [ exact RCP.no_local_slots | left; intros f; reflexivity
    | .. | exact closed_repr_upx | ];
    vm_compute; reflexivity.
Qed.

Theorem rebuild_repr_upx_local_false :
  rebuild_repr_upx_local_false_statement.
Proof.
  intros H. apply closed_not_observably.
  apply (H Auto no_local interface unit_expr tables tables1 cannot_change
           dominated to_unbox tcr true (fun _ => false)
           (fun id => Pos.eqb id 54));
    [ exact RCP.no_local_slots | .. | exact closed_repr_upx | ];
    vm_compute; reflexivity.
Qed.

Theorem rebuild_repr_upx_checked_refines_cc_false :
  rebuild_repr_upx_checked_refines_cc_false_statement.
Proof.
  intros H. apply closed_not_refines.
  apply (H Auto no_local interface unit_expr tables tables1 cannot_change
           dominated to_unbox tcr true (fun _ => false)
           (fun id => Pos.eqb id 54));
    [ exact RCP.no_local_slots | .. | exact closed_repr_upx | ];
    vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* With types                                                               *)
(* ======================================================================== *)

(* The first rebuild with types is the first rebuild. *)
Lemma closed_first_types :
  FlambdaReaperTypesSpec.first_rebuild_with_types Auto no_local interface
    unit_expr tables cannot_change true
  = first_rebuild Auto interface unit_expr tables cannot_change true.
Proof. vm_compute. reflexivity. Qed.

(* The rebuild with types in the mode of the fix goes wrong. *)
Lemma closed_rebuilt_types_wrong :
  behaves
    (State
       (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types no_local
          (traverse_unit Auto interface unit_expr) tables cannot_change
          (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
          true unit_expr)
       [] [] empty_static_env empty_heap no_reads)
    Goes_wrong.
Proof. exists 40; vm_compute; reflexivity. Qed.

Lemma closed_types_not_observably :
  ~ program_refines_observably unit_expr
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types no_local
         (traverse_unit Auto interface unit_expr) tables cannot_change
         (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
         true unit_expr).
Proof.
  intros [_ [_ Hwrong]].
  pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _
                closed_unit_exits (Hwrong closed_rebuilt_types_wrong)) as Heq.
  discriminate Heq.
Qed.

Lemma closed_types_not_refines :
  ~ program_refines
      (FlambdaReaperTypesSpec.first_rebuild_with_types Auto no_local interface
         unit_expr tables cannot_change true)
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types no_local
         (traverse_unit Auto interface unit_expr) tables cannot_change
         (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
         true unit_expr).
Proof.
  rewrite closed_first_types. intros [Hexit _].
  pose proof (FlambdaSemanticsProofs.behaviour_unique _ _ _
                (Hexit _ _ _ closed_first_exits) closed_rebuilt_types_wrong)
    as Heq.
  discriminate Heq.
Qed.

(* The unit is of the class with the first rebuild with types. *)
Lemma closed_repr_upx_types :
  repr_flow_upx_nr (fun _ => false) (fun id => Pos.eqb id 54) no_local
    (traverse_unit Auto interface unit_expr) tables cannot_change
    (unit_code_deps Auto interface unit_expr) dominated to_unbox tcr
    (traverse_unit Auto interface
       (FlambdaReaperTypesSpec.first_rebuild_with_types Auto no_local
          interface unit_expr tables cannot_change true))
    tables1 unit_expr
  = true.
Proof. rewrite closed_first_types. exact closed_repr_upx. Qed.

Lemma closed_least :
  FlambdaReaperLeastSpec.least_solution no_local
    (traverse_unit Auto interface unit_expr) tables.
Proof.
  apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40).
  vm_compute. reflexivity.
Qed.

Theorem rebuild_repr_upx_with_types_local_false :
  rebuild_repr_upx_with_types_local_false_statement.
Proof.
  intros H. apply closed_types_not_observably.
  apply (H Auto no_local interface unit_expr tables tables1 cannot_change
           dominated to_unbox tcr true (fun _ => false)
           (fun id => Pos.eqb id 54));
    [ exact closed_least | exact RCP.no_local_slots | ..
    | exact closed_repr_upx_types | ];
    vm_compute; reflexivity.
Qed.

Theorem rebuild_repr_upx_with_types_observably_false :
  rebuild_repr_upx_with_types_observably_false_statement.
Proof.
  intros H. apply closed_types_not_observably.
  apply (H Auto no_local interface unit_expr tables tables1 cannot_change
           dominated to_unbox tcr true (fun _ => false)
           (fun id => Pos.eqb id 54));
    [ exact closed_least | exact RCP.no_local_slots
    | left; intros f; reflexivity | .. | exact closed_repr_upx_types | ];
    vm_compute; reflexivity.
Qed.

Theorem rebuild_repr_upx_checked_types_refines_cc_false :
  rebuild_repr_upx_checked_types_refines_cc_false_statement.
Proof.
  intros H. apply closed_types_not_refines.
  apply (H Auto no_local interface unit_expr tables tables1 cannot_change
           dominated to_unbox tcr true (fun _ => false)
           (fun id => Pos.eqb id 54));
    [ exact RCP.no_local_slots | .. | exact closed_repr_upx_types | ];
    vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* The class with the link checked                                          *)
(* ======================================================================== *)

Section WithinCalls.

Variable F : FlambdaReaperGraphSpec.facts.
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

Abbreviation g_expr cp kinds C e :=
  (repr_expr_g F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up cp kinds C e).

(* [callp'] holds of the calls [calls] where [callp] does. *)
Definition wider_on (calls : list apply_expr) : Prop :=
  ∀ (C : finite_map (list decision * bool)) (ap : apply_expr),
    ap ∈ calls -> callp C ap = true -> callp' C ap = true.

Lemma wider_on_incl (l l' : list apply_expr) :
  incl l l' -> wider_on l' -> wider_on l.
Proof. intros Hi H C ap Hin. exact (H C ap (Hi ap Hin)). Qed.

Lemma g_within_calls :
  (∀ e : expr, ∀ kinds C,
     wider_on (FlambdaReaperFixFailsSpec.calls_of e) ->
     g_expr callp kinds C e = true -> g_expr callp' kinds C e = true)
  ∧ (∀ h : continuation_handler, ∀ kinds C ds,
       wider_on (FlambdaReaperFixFailsSpec.handler_calls_of h) ->
       repr_handler_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp kinds C ds h
       = true ->
       repr_handler_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp' kinds C ds h
       = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH kinds C Hw H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *.
    apply andb_true_iff in H as [Hh Hb].
    rewrite Hh, (IH _ _ Hw Hb). reflexivity.
  - (* Let_static *)
    intros bindings body IHcode IH kinds C Hw H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *.
    apply andb_true_iff in H as [Hbs Hb].
    rewrite (IH _ _ (wider_on_incl _ _ (incl_appr _ (incl_refl _)) Hw) Hb),
      andb_true_r.
    rewrite forallb_forall in Hbs |- *. intros b Hin.
    specialize (Hbs b Hin).
    destruct b as [id c | id | s const];
      cbn [repr_binding_g] in *; [ | reflexivity | exact Hbs ].
    assert (Hwc : wider_on (FlambdaReaperFixFailsSpec.calls_of
                              (code_body c))).
    { refine (wider_on_incl _ _ _ Hw). intros ap Hap.
      apply in_or_app. left. apply in_flat_map.
      exists (Bind_code id c). split; [ exact Hin | ].
      destruct c. exact Hap. }
    exact (FlambdaReaperUnboxingRefinesClosuresUpProofs.code_within_gg F sol
             cannot_change code_deps unit_code_ids codes unboxed changed
             my_closures nr up callp callp' id c
             (fun kinds C => IHcode id c Hin kinds C Hwc) Hbs).
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH kinds C Hw H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hh Hb].
    apply andb_true_iff. split.
    + exact (IHh _ _ _ (wider_on_incl _ _ (incl_appl _ (incl_refl _)) Hw)
               Hh).
    + exact (IH _ _ (wider_on_incl _ _ (incl_appr _ (incl_refl _)) Hw) Hb).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH kinds C Hw H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hhs Hb].
    rewrite (IH _ _ (wider_on_incl _ _ (incl_appr _ (incl_refl _)) Hw) Hb),
      andb_true_r.
    rewrite forallb_forall in Hhs |- *. intros [k h] Hin.
    apply (IHh k h Hin); [ | exact (Hhs _ Hin) ].
    refine (wider_on_incl _ _ _ Hw). intros ap Hap.
    apply in_or_app. left. apply in_flat_map.
    exists (k, h). split; [ exact Hin | exact Hap ].
  - (* Apply *)
    intros ap kinds C Hw H. cbn [repr_expr_g] in *.
    exact (Hw C ap (or_introl eq_refl) H).
  - (* Apply_cont *)
    intros ac kinds C _ H. exact H.
  - (* Switch *)
    intros scrutinee arms kinds C _ H. exact H.
  - (* Invalid *)
    intros kinds C _ _. reflexivity.
  - (* Handler *)
    intros params md handler IH kinds C ds Hw H.
    cbn [repr_handler_g FlambdaReaperFixFailsSpec.handler_calls_of] in *.
    apply andb_true_iff in H as [H Hb]. rewrite H. cbn [andb].
    exact (IH _ _ Hw Hb).
Qed.

End WithinCalls.

(* A call whose callee the link checks allows no code of [up]: a code of
   the table does not change its calling convention. *)
Lemma up_unknown_call_false (sol : solution) (cc : list node)
    (code_deps : finite_map code_dep) (unit_code_ids : list code_id)
    (codes : finite_map code_metadata)
    (unboxed : list (node * unboxed_fields))
    (changed : list (node * closure_repr)) (my_closures : finite_map variable)
    (reach : bool -> variable -> code_id -> bool) (up : code_id -> bool)
    (C : finite_map (list decision * bool)) (ap : apply_expr) :
  match ap_callee ap, ap_call_kind ap with
  | Var f, Indirect_unknown_arity =>
    forallb
      (fun '(id, _) =>
         negb (up id && reach false f id) || mem_node (Node_code_id id) cc)
      codes
  | _, _ => true
  end
  = true ->
  up_unknown_call sol (fun n => mem_node n cc) code_deps unit_code_ids codes
    unboxed changed my_closures reach up C ap
  = false.
Proof.
  intros H. unfold up_unknown_call.
  destruct (ap_callee ap) as [f | | ]; try reflexivity.
  destruct (ap_call_kind ap); try reflexivity.
  apply andb_false_iff. right.
  apply not_true_iff_false. intros Hex.
  apply existsb_exists in Hex as ([id md] & Hin & Hp).
  rewrite forallb_forall in H. specialize (H _ Hin). cbn beta iota in H.
  apply orb_true_iff in H as [H | H].
  - apply negb_true_iff in H. rewrite H in Hp.
    rewrite !andb_false_l in Hp. discriminate Hp.
  - apply andb_true_iff in Hp as [_ Hm].
    unfold code_change_u in Hm.
    unfold cannot_change_calling_convention in Hm. cbv beta in Hm.
    rewrite H, orb_true_r in Hm.
    destruct (code_pdescs _ _ _ _ _ _ _) as [[pds x] | ];
      discriminate Hm.
Qed.

Theorem repr_upx_link_within_up : repr_upx_link_within_up_statement.
Proof.
  intros nr up is_local F T cc code_deps dominated to_unbox tcr reach rem e
    Hlink.
  unfold repr_upx_unboxing_nr, repr_up_unboxing_nr. cbv zeta. intros H.
  apply andb_true_iff in H as [H Huses]. rewrite Huses, andb_true_r.
  refine (proj1 (g_within_calls _ _ _ _ _ _ _ _ _ _ _ _ _) e [] [] _ H).
  intros C ap Hin Hc. unfold repr_call_ux in Hc.
  apply orb_true_iff in Hc as [Hc | Hc]; [ exact Hc | ].
  unfold upx_reach_in_table in Hlink. rewrite forallb_forall in Hlink.
  rewrite (up_unknown_call_false _ _ _ _ _ _ _ _ _ _ C ap (Hlink ap Hin))
    in Hc.
  discriminate Hc.
Qed.

Theorem rebuild_repr_upx_link_refines_cc :
  rebuild_repr_upx_link_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (FlambdaReaperUnboxingRefinesClosuresUpProofs.rebuild_repr_up_refines_cc
           flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
           Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1
           (repr_upx_link_within_up nr up is_local _ T cc _ dominated to_unbox
              tcr _ _ e Hlink Hrepr)
           Hcheck).
Qed.

Theorem rebuild_repr_upx_link_observably :
  rebuild_repr_upx_link_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1
    Hlrs1 Hrepr Hlink Hcheck.
  exact (FlambdaReaperUnboxingRefinesClosuresUpProofs.rebuild_repr_up_observably
           flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
           Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
           Hclosed1 Hlrs1
           (repr_upx_link_within_up nr up is_local _ T cc _ dominated to_unbox
              tcr _ _ e Hlink Hrepr)
           Hcheck).
Qed.

Theorem rebuild_repr_upx_link_local : rebuild_repr_upx_link_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1
    Hlrs1 Hrepr Hlink Hcheck.
  exact (FlambdaReaperUnboxingRefinesClosuresUpProofs.rebuild_repr_up_local
           flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
           Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
           Hclosed1 Hlrs1
           (repr_upx_link_within_up nr up is_local _ T cc _ dominated to_unbox
              tcr _ _ e Hlink Hrepr)
           Hcheck).
Qed.

Theorem rebuild_repr_upx_link_with_types_refines_cc :
  rebuild_repr_upx_link_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
    Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (FlambdaReaperUnboxingRefinesClosuresUpProofs
         .rebuild_repr_up_with_types_refines_cc
           flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hslots
           Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1
           (repr_upx_link_within_up nr up is_local _ T cc _ dominated to_unbox
              tcr _ _ e Hlink Hrepr)
           Hcheck).
Qed.

Theorem rebuild_repr_upx_link_with_types_local :
  rebuild_repr_upx_link_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hleast
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (FlambdaReaperUnboxingRefinesClosuresUpProofs
         .rebuild_repr_up_with_types_local
           flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hleast
           Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid
           Hfrag1 Hclosed1 Hlrs1
           (repr_upx_link_within_up nr up is_local _ T cc _ dominated to_unbox
              tcr _ _ e Hlink Hrepr)
           Hcheck).
Qed.

Theorem rebuild_repr_upx_link_with_types_observably :
  rebuild_repr_upx_link_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hleast
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hrepr Hlink Hcheck.
  exact (FlambdaReaperUnboxingRefinesClosuresUpProofs
         .rebuild_repr_up_with_types_observably
           flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up Hleast
           Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
           Hfrag1 Hclosed1 Hlrs1
           (repr_upx_link_within_up nr up is_local _ T cc _ dominated to_unbox
              tcr _ _ e Hlink Hrepr)
           Hcheck).
Qed.

Theorem upx_link_example : upx_link_example_statement.
Proof. split; vm_compute; reflexivity. Qed.

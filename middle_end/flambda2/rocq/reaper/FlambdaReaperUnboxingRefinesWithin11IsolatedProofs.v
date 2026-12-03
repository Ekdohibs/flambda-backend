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

(* The traversal of every unit of the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v passes [returns_isolated] of
   FlambdaReaperUnboxingRefinesWithin11Spec.v. Nothing here needs review.

   [restricted]: the places of the nodes of a fact that [returns_isolated]
   looks at. [good Rp]: a constructor at a field of a return holds a node
   of [Rp], and no node of [Rp] is at those places.

   The code of the unit is prepared first. [prepare_code] makes the
   return and exception nodes of the code, then the other nodes of its
   code dep and its tuple, then the nodes of the partial applications of
   its witnesses of unknown arity: the nodes of the returns, [Rp], are
   made before and after the others, which are at the places of
   [restricted] or in the code dep ([cd_nonret]) ([prepare_code_split]).
   [pinv] holds along the preparation ([pinv_prepare_bindings]).

   After that, no step adds a constructor at a field of a return, and each
   step puts at those places nodes that are not made, nodes that it makes
   (after those of [Rp]), the nodes [cd_nonret] of a code dep, and the
   closures of the deps ([all_good], [post_traverse], [ag_resolve]). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin11Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperCallingConventions.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module AW.
  Import FlambdaReaperLeastProofs.AutoWidgets.
  Abbreviation fresh_list_spec := fresh_list_spec (only parsing).
End AW.

(* ======================================================================== *)
(* The places that [returns_isolated] looks at                              *)
(* ======================================================================== *)

Definition restricted (fct : fact) : list node :=
  match fct with
  | Fact_accessor _ _ b => [b]
  | Fact_argument fr _ b => [fr; b]
  | Fact_alias _ fr | Fact_propagate _ _ fr | Fact_alias_if_any_source _ _ fr =>
    [fr]
  | Fact_constructor _ f fr => if is_return_field f then [] else [fr]
  | Fact_use _ _ | Fact_parameter _ _ _ | Fact_any_usage _ | Fact_any_source _
  | Fact_any_source_if_used _ _ => []
  end.

(* The nodes of a code dep that the delayed facts and the traversal of the
   code put at those places. *)
Definition cd_nonret (cd : code_dep) : list node :=
  cd_my_closure cd :: cd_known_arity_call_witness cd
  :: cd_params cd ++ cd_unknown_arity_call_witnesses cd.

Definition made_lt (x : node) (p : positive) : Prop :=
  ∀ m, x = Node_made m -> (m < p)%positive.

Definition not_made (x : node) : Prop := ∀ m, x <> Node_made m.

Definition good (Rp : node -> Prop) (g : fact) : Prop :=
  (∀ b k x, g = Fact_constructor b (Field_return_of_call k) x -> Rp x)
  ∧ ∀ x, x ∈ restricted g -> ~ Rp x.

Lemma isolated_of_good (Rp : node -> Prop) (L : list fact) :
  (∀ g, g ∈ L -> good Rp g) -> returns_isolated (facts_of_list L) = true.
Proof.
  intros H.
  assert (Hret : ∀ x, is_return_node (facts_of_list L) x = true -> Rp x).
  { intros x Hx. unfold is_return_node in Hx.
    apply existsb_exists in Hx as ([[b f] m] & Hin & E).
    apply andb_true_iff in E as [Ef Em]. apply node_eqb_eq in Em. subst m.
    cbn [f_constructor facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> -> ->.
    destruct f; try discriminate Ef.
    exact (proj1 (H _ Hf) _ _ _ eq_refl). }
  assert (Hnot : ∀ fct x, fct ∈ L -> x ∈ restricted fct ->
            is_return_node (facts_of_list L) x = false).
  { intros fct x Hf Hx. destruct (is_return_node _ x) eqn:E;
      [ | reflexivity ].
    exfalso. exact (proj2 (H _ Hf) x Hx (Hret x E)). }
  unfold returns_isolated.
  repeat (apply andb_true_iff; split); apply forallb_forall.
  - intros [[t f] b] Hin. cbn [f_accessor facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> -> ->. cbv beta iota.
    rewrite (Hnot _ b Hf (or_introl eq_refl)). reflexivity.
  - intros [[fr i] b] Hin. cbn [f_argument facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> -> ->. cbv beta iota.
    rewrite (Hnot _ fr Hf (or_introl eq_refl)),
      (Hnot _ b Hf (or_intror (or_introl eq_refl))).
    reflexivity.
  - intros [t fr] Hin. cbn [f_alias facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> ->. cbv beta iota.
    rewrite (Hnot _ fr Hf (or_introl eq_refl)). reflexivity.
  - intros [[c t] fr] Hin. cbn [f_propagate facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> -> ->. cbv beta iota.
    rewrite (Hnot _ fr Hf (or_introl eq_refl)). reflexivity.
  - intros [[c t] fr] Hin. cbn [f_alias_if_any_source facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> -> ->. cbv beta iota.
    rewrite (Hnot _ fr Hf (or_introl eq_refl)). reflexivity.
  - intros [[b f] fr] Hin. cbn [f_constructor facts_of_list] in Hin.
    apply in_flat_map in Hin as (fct & Hf & Hin).
    destruct fct; cbn in Hin; try contradiction.
    destruct Hin as [E | []]. injection E as -> -> ->. cbv beta iota.
    destruct (is_return_field f) eqn:Ef; [ reflexivity | ].
    assert (Hx : fr ∈ restricted (Fact_constructor b f fr))
      by (cbn [restricted]; rewrite Ef; left; reflexivity).
    rewrite (Hnot _ fr Hf Hx). reflexivity.
Qed.

(* ======================================================================== *)
(* After the preparation of the code                                        *)
(* ======================================================================== *)

Section Post.

Variable Rp : node -> Prop.
Variable Np : positive.
Hypothesis HRp : ∀ x, Rp x -> ∃ m, x = Node_made m ∧ (m < Np)%positive.

Lemma nrp_not_made (x : node) : not_made x -> ~ Rp x.
Proof.
  intros H Hx. destruct (HRp x Hx) as (m & -> & _). exact (H m eq_refl).
Qed.

Lemma nrp_simple (s : simple) : ~ Rp (node_of_simple s).
Proof. apply nrp_not_made. intros m. destruct s; discriminate. Qed.

Lemma nrp_ge (m : positive) : (Np <= m)%positive -> ~ Rp (Node_made m).
Proof.
  intros Hle Hx. destruct (HRp _ Hx) as (m' & E & Hlt). injection E as <-.
  lia.
Qed.

Definition all_good (a : acc) : Prop :=
  (∀ g, g ∈ acc_facts a -> good Rp g)
  ∧ (∀ d, d ∈ acc_apply_deps a -> ~ Rp (ad_apply_closure d))
  ∧ (∀ d, d ∈ acc_closure_deps a ->
       ~ Rp (cld_let_bound_name_of_the_closure d))
  ∧ (∀ id cd, (id, cd) ∈ acc_code_deps a -> ∀ x, x ∈ cd_nonret cd -> ~ Rp x)
  ∧ (Np <= acc_next a)%positive.

Ltac nrp_close :=
  first [ apply nrp_simple
        | assumption
        | apply nrp_not_made; let m := fresh in intros m; discriminate
        | solve [ eauto ]
        | idtac ].

Ltac good_tac :=
  split;
  [ let E := fresh "E" in intros ? ? ? E; discriminate E
  | let y := fresh "y" in let Hy := fresh "Hy" in
    intros y Hy; cbn [restricted is_return_field] in Hy;
    repeat match type of Hy with
           | _ ∈ (_ :: _) => destruct Hy as [<- | Hy]; [ nrp_close | ]
           | _ ∈ [] => destruct Hy
           end ].

Ltac facts_tac :=
  let g := fresh "g" in let H := fresh "H" in
  intros g H;
  repeat match type of H with
  | In _ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | In _ (map _ _) =>
    let y := fresh "y" in let Hy := fresh "Hy" in
    apply in_map_iff in H; destruct H as [y [H Hy]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in let Hy := fresh "Hy" in
    apply in_flat_map in H; destruct H as [y [Hy H]]
  | In _ (_ :: _) => destruct H as [H | H]
  | In _ [] => destruct H
  | In _ (match ?t with _ => _ end) => destruct t
  end;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; good_tac.

Lemma ag_add (L : list fact) (a : acc) :
  all_good a -> (∀ g, g ∈ L -> good Rp g) -> all_good (add_facts L a).
Proof.
  intros (H1 & H2 & H3 & H4 & H5) HL.
  split; [ | exact (conj H2 (conj H3 (conj H4 H5))) ].
  intros g Hg. cbn [add_facts acc_facts] in Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ exact (HL g Hg) | exact (H1 g Hg) ].
Qed.

Lemma ag_keeps (a a' : acc) :
  all_good a -> acc_facts a' = acc_facts a ->
  acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a ->
  acc_code_deps a' = acc_code_deps a ->
  (acc_next a <= acc_next a')%positive -> all_good a'.
Proof.
  intros (H1 & H2 & H3 & H4 & H5) E1 E2 E3 E4 Hle.
  split; [ intros g Hg; rewrite E1 in Hg; exact (H1 g Hg) | ].
  split; [ intros d Hd; rewrite E2 in Hd; exact (H2 d Hd) | ].
  split; [ intros d Hd; rewrite E3 in Hd; exact (H3 d Hd) | ].
  split; [ intros id cd Hd; rewrite E4 in Hd; exact (H4 id cd Hd) | lia ].
Qed.

Lemma ag_fresh (a : acc) :
  all_good a -> all_good (snd (fresh a)) ∧ ~ Rp (fst (fresh a)).
Proof.
  intros H. split.
  - apply (ag_keeps a); try reflexivity; [ exact H | cbn; lia ].
  - cbn [fresh fst]. apply nrp_ge. exact (proj2 (proj2 (proj2 (proj2 H)))).
Qed.

Lemma ag_fresh_list (n : nat) :
  ∀ a, all_good a ->
  all_good (snd (fresh_list n a)) ∧ ∀ x, x ∈ fst (fresh_list n a) -> ~ Rp x.
Proof.
  induction n as [ | n IH]; intros a H; [ split; [ exact H | intros x [] ] | ].
  cbn [fresh_list]. destruct (ag_fresh a H) as [G0 N0].
  destruct (fresh a) as [x0 a0] eqn:E. cbn [fst snd] in G0, N0.
  destruct (IH a0 G0) as [G1 N1].
  destruct (fresh_list n a0) as [xs a1] eqn:E1. cbn [fst snd] in G1, N1 |- *.
  split; [ exact G1 | intros x [<- | Hx]; [ exact N0 | exact (N1 x Hx) ] ].
Qed.

Lemma ag_note (s : simple) (a : acc) : all_good a -> all_good (note_simple s a).
Proof.
  intros H. destruct s; exact H.
Qed.

Lemma ag_notes (l : list simple) (a : acc) :
  all_good a -> all_good (note_simples l a).
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_note. exact H.
Qed.

Lemma ag_push_apply (d : apply_dep) (a : acc) :
  all_good a -> ~ Rp (ad_apply_closure d) -> all_good (push_apply_dep d a).
Proof.
  intros (H1 & H2 & H3 & H4 & H5) Hd.
  split; [ exact H1 | split; [ | exact (conj H3 (conj H4 H5)) ] ].
  intros d' [<- | Hd']; [ exact Hd | exact (H2 d' Hd') ].
Qed.

Lemma ag_push_closure (d : closure_dep) (a : acc) :
  all_good a -> ~ Rp (cld_let_bound_name_of_the_closure d) ->
  all_good (push_closure_dep d a).
Proof.
  intros (H1 & H2 & H3 & H4 & H5) Hd.
  split; [ exact H1 | split; [ exact H2 | split; [ | exact (conj H4 H5) ] ] ].
  intros d' [<- | Hd']; [ exact Hd | exact (H3 d' Hd') ].
Qed.

Lemma ag_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  all_good a -> all_good (cond_any_usage env s a).
Proof.
  intros H. unfold cond_any_usage.
  destruct (env_current_code_id env); apply ag_add;
    try (apply ag_note; exact H); facts_tac.
Qed.

Lemma ag_cond_alias (env : traverse_env) (x y : node) (a : acc) :
  ~ Rp x -> all_good a -> all_good (cond_alias env x y a).
Proof.
  intros Hx H. unfold cond_alias.
  destruct (env_current_code_id env); apply ag_add; try exact H; facts_tac.
Qed.

Lemma ag_block_deps (base : node) (fields : list simple) (a : acc) :
  all_good a -> all_good (block_deps base fields a).
Proof.
  intros H. unfold block_deps. apply ag_add; [ apply ag_notes; exact H | ].
  facts_tac.
Qed.

Ltac ag_auto H :=
  repeat first
    [ exact H
    | apply ag_add; [ | facts_tac ]
    | apply ag_note
    | apply ag_notes
    | apply ag_cond_any_usage
    | apply ag_block_deps
    | destruct (prim_has_arbitrary_effects _) ].

Lemma ag_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  all_good a -> all_good (traverse_prim env x p args a).
Proof.
  intros H. unfold traverse_prim.
  destruct p as [u | b | v | h | rp];
    [ destruct u | | destruct v | destruct h | destruct rp ];
    try destruct variant_only; try destruct mut;
    destruct args as [ | s0 [ | s1 rest ] ]; cbn beta iota;
    ag_auto H.
Qed.

Lemma ag_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) :
  (∀ base c, (base, c) ∈ closures -> ~ Rp base) ->
  (∀ f n, (f, n) ∈ function_slots -> ~ Rp n) ->
  ∀ a, all_good a ->
  all_good (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  intros Hc Hf. unfold record_set_of_closures_deps.
  induction closures as [ | [base code] closures IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH.
  { intros b c Hin. exact (Hc b c (or_intror Hin)). }
  apply ag_add.
  - apply ag_notes. destruct code;
      [ apply ag_push_closure; [ exact H | exact (Hc _ _ (or_introl eq_refl)) ]
      | exact H ].
  - facts_tac.
Qed.

Lemma ag_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc),
    all_good a ->
    all_good (snd (closures_of_set x slot others decls a))
    ∧ ∀ f n id, (f, n, id) ∈ fst (closures_of_set x slot others decls a) ->
        ~ Rp n.
Proof.
  induction decls as [ | [f id] decls IH]; intros a H;
    [ split; [ exact H | intros ? ? ? [] ] | ].
  cbn [closures_of_set].
  destruct (if Pos.eqb f slot then (Node_variable x, a)
            else match lookup f others with
                 | Some y => (Node_variable y, a)
                 | None => fresh a
                 end) as [name b] eqn:E.
  assert (Hb : all_good b ∧ ~ Rp name).
  { destruct (Pos.eqb f slot).
    - injection E as <- <-. split; [ exact H | ].
      apply nrp_not_made. intros m; discriminate.
    - destruct (lookup f others).
      + injection E as <- <-. split; [ exact H | ].
        apply nrp_not_made. intros m; discriminate.
      + pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0. }
  destruct Hb as [Hb Hn].
  destruct (IH b Hb) as [G1 N1].
  destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
  cbn [fst snd] in G1, N1 |- *. split; [ exact G1 | ].
  intros f' n' id' [Ee | Hin]; [ injection Ee as <- <- <-; exact Hn | ].
  exact (N1 f' n' id' Hin).
Qed.

Lemma ag_traverse_named (env : traverse_env) (x : variable) (d : named)
    (a : acc) :
  all_good a -> all_good (traverse_named env x d a).
Proof.
  intros H.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [traverse_named].
  - apply ag_add; [ apply ag_note; exact H | facts_tac ].
  - apply ag_traverse_prim. exact H.
  - apply ag_record_set; [ | | exact H ].
    + intros b c [E | []]. injection E as <- _.
      apply nrp_not_made. intros m; discriminate.
    + intros f n [].
  - unfold traverse_closure_of_set.
    destruct (among slot (map fst (compact decls))); [ | exact H ].
    destruct (ag_closures_of_set x slot (set_closures_of env x)
                (compact decls) a H) as [G0 N0].
    destruct (closures_of_set x slot (set_closures_of env x) (compact decls)
                a) as [closures b] eqn:E.
    cbn [fst snd] in G0, N0.
    apply ag_record_set; [ | | exact G0 ].
    + intros base c Hin. apply in_map_iff in Hin
        as ([[f n] id] & E1 & Hin). injection E1 as <- _.
      exact (N0 f n id Hin).
    + intros f n Hin. apply in_map_iff in Hin
        as ([[f' n'] id] & E1 & Hin). injection E1 as <- <-.
      exact (N0 f' n' id Hin).
  - apply ag_add; [ apply ag_note; exact H | facts_tac ].
  - apply ag_add; [ apply ag_note; exact H | facts_tac ].
  - apply ag_add; [ apply ag_note; exact H | facts_tac ].
Qed.

Lemma ag_known_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  all_good a ->
  all_good (snd (make_known_arity_apply_widget env ap ret exn a))
  ∧ ~ Rp (fst (make_known_arity_apply_widget env ap ret exn a)).
Proof.
  intros H. unfold make_known_arity_apply_widget.
  destruct (ag_fresh a H) as [G1 N1].
  destruct (fresh a) as [wit b] eqn:F1. cbn [fst snd] in G1, N1.
  destruct (ag_fresh b G1) as [G2 N2].
  destruct (fresh b) as [cal c] eqn:F2. cbn [fst snd] in G2, N2.
  destruct (ag_fresh c G2) as [G3 N3].
  destruct (fresh c) as [an d] eqn:F3. cbn [fst snd] in G3, N3 |- *.
  split; [ | exact N3 ].
  apply ag_cond_alias; [ exact N3 | ].
  apply ag_add; [ apply ag_notes; exact G3 | facts_tac ].
Qed.

Lemma ag_unknown_deps (ret : list node) (exn cal : node) :
  ∀ (gw : list (list simple * node)) (a : acc),
    (∀ g w, (g, w) ∈ gw -> ~ Rp w) ->
    all_good a -> all_good (unknown_arity_apply_deps ret exn cal gw a).
Proof.
  induction gw as [ | [first w] rest IH]; intros a Hw H; [ exact H | ].
  cbn [unknown_arity_apply_deps].
  assert (Nw : ~ Rp w) by exact (Hw _ _ (or_introl eq_refl)).
  set (b := add_facts _ a).
  assert (Hb : all_good b) by (apply ag_add; [ exact H | facts_tac ]).
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | facts_tac ].
  - destruct (ag_fresh b Hb) as [G0 N0].
    destruct (fresh b) as [v c] eqn:E. cbn [fst snd] in G0, N0.
    apply IH; [ intros g w' Hin; exact (Hw g w' (or_intror Hin)) | ].
    apply ag_add; [ exact G0 | facts_tac ].
Qed.

Lemma in_combine_r' {A B : Type} (l1 : list A) (l2 : list B) (x : A) (y : B) :
  (x, y) ∈ combine l1 l2 -> y ∈ l2.
Proof. apply in_combine_r. Qed.

Lemma ag_unknown_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  all_good a ->
  all_good (snd (make_unknown_arity_apply_widget env ap ret exn a))
  ∧ ~ Rp (fst (make_unknown_arity_apply_widget env ap ret exn a)).
Proof.
  intros H. unfold make_unknown_arity_apply_widget.
  destruct (ag_fresh a H) as [G1 N1].
  destruct (fresh a) as [cal b] eqn:F1. cbn [fst snd] in G1, N1.
  set (b1 := add_fact (Fact_any_usage cal) b).
  assert (Hb1 : all_good b1) by (apply ag_add; [ exact G1 | facts_tac ]).
  set (groups := at_least_one_group _).
  destruct (ag_fresh_list (length groups) b1 Hb1) as [G2 N2].
  destruct (fresh_list (length groups) b1) as [ws c] eqn:F2.
  cbn [fst snd] in G2, N2.
  set (c1 := note_simples (ap_args ap) c).
  set (d := unknown_arity_apply_deps ret exn cal (combine groups ws) c1).
  assert (Hd : all_good d).
  { apply ag_unknown_deps; [ | apply ag_notes; exact G2 ].
    intros g w Hin. exact (N2 w (in_combine_r _ _ _ _ Hin)). }
  destruct (ag_fresh d Hd) as [G3 N3].
  destruct (fresh d) as [an d1] eqn:F3. cbn [fst snd] in G3, N3.
  destruct ws as [ | w0 ws']; cbn [fst snd];
    [ exact (conj G3 N3) | ].
  split; [ | exact N3 ].
  apply ag_cond_alias; [ exact N3 | exact G3 ].
Qed.

Lemma ag_add_apply (env : traverse_env) (id : code_id) (cl cw : node)
    (b : bool) (a : acc) :
  ~ Rp cl -> all_good a -> all_good (add_apply env id cl cw b a).
Proof.
  intros Hc H. unfold add_apply. destruct b.
  - destruct (ag_fresh a H) as [G1 N1].
    destruct (fresh a) as [n1 a1] eqn:E1. cbn [snd fst] in G1, N1.
    destruct (ag_fresh a1 G1) as [G2 N2].
    destruct (fresh a1) as [n2 a2] eqn:E2. cbn [snd fst] in G2, N2.
    apply ag_push_apply; [ apply ag_add; [ exact G2 | facts_tac ] | ].
    exact N1.
  - apply ag_push_apply; [ exact H | exact Hc ].
Qed.

Lemma ag_call_kind (env : traverse_env) (ap : apply_expr) (exn : node)
    (ret : list node) (a : acc) :
  all_good a -> all_good (traverse_call_kind env ap exn ret a).
Proof.
  intros H. unfold traverse_call_kind.
  pose proof (nrp_simple (ap_callee ap)) as Hcl.
  set (b := note_simple (ap_callee ap) a).
  assert (Hb : all_good b) by (apply ag_note; exact H).
  destruct (ap_call_kind ap) as [id | | o].
  - destruct (ag_known_widget env ap ret exn b Hb) as [Hw Nw].
    destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd fst] in Hw, Nw.
    assert (Hc1 : all_good (add_fact (Fact_accessor cw
                    (Field_call_witness Known_arity_code_pointer)
                    (node_of_simple (ap_callee ap))) c))
      by (apply ag_add; [ exact Hw | facts_tac ]).
    destruct (env_should_preserve_direct_calls env);
      try destruct (negb _);
      first [ exact Hc1 | apply ag_add_apply; [ exact Hcl | exact Hc1 ] ].
  - destruct (ag_unknown_widget env ap ret exn b Hb) as [Hw Nw].
    destruct (make_unknown_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd fst] in Hw, Nw.
    apply ag_add; [ exact Hw | facts_tac ].
  - destruct (ag_known_widget env ap ret exn b Hb) as [Hw Nw].
    destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd fst] in Hw, Nw.
    apply ag_add; [ exact Hw | facts_tac ].
Qed.

Lemma ag_find_cont (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  all_good a -> all_good (snd (find_cont env c n a)).
Proof.
  intros H. unfold find_cont. destruct (lookup c _); [ exact H | ].
  destruct (ag_fresh_list n a H) as [G0 N0].
  destruct (fresh_list n a) as [ps b] eqn:E. cbn [snd fst] in G0, N0 |- *.
  apply ag_add; [ exact G0 | facts_tac ].
Qed.

Lemma ag_traverse_apply (env : traverse_env) (ap : apply_expr) (a : acc) :
  all_good a -> all_good (traverse_apply env ap a).
Proof.
  intros H. unfold traverse_apply.
  pose proof (ag_find_cont env (ap_continuation ap)
                (length (unarize (ap_return_arity ap))) a H) as Hb.
  destruct (find_cont env (ap_continuation ap) _ a) as [rs b] eqn:K1.
  cbn [snd] in Hb.
  pose proof (ag_find_cont env (ap_exn_continuation ap)
                (Datatypes.S (length (ap_exn_extra_args ap))) b Hb) as Hc.
  destruct (find_cont env (ap_exn_continuation ap) _ b) as [eps c] eqn:K2.
  cbn [snd] in Hc.
  destruct eps as [ | p rest].
  - destruct (ag_fresh c Hc) as [G0 _].
    destruct (fresh c) as [x d] eqn:E. cbn [snd] in G0.
    exact (ag_call_kind env ap x rs d G0).
  - apply ag_call_kind. apply ag_add; [ apply ag_notes; exact Hc | ].
    facts_tac.
Qed.

Lemma ag_apply_cont_deps (env : traverse_env) (ac : apply_cont) (a : acc) :
  all_good a -> all_good (apply_cont_deps env ac a).
Proof.
  intros H. unfold apply_cont_deps.
  pose proof (ag_find_cont env (ac_continuation ac) (length (ac_args ac)) a H)
    as Hb.
  destruct (find_cont env (ac_continuation ac) _ a) as [ps b] eqn:E.
  cbn [snd] in Hb.
  apply ag_add; [ apply ag_notes; exact Hb | facts_tac ].
Qed.

Lemma ag_traverse_switch (env : traverse_env) (s : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  all_good a -> all_good (traverse_switch env s arms a).
Proof.
  intros H. unfold traverse_switch.
  generalize (cond_any_usage env s a) (ag_cond_any_usage env s a H).
  induction (Keyed.compact Z.eqb arms) as [ | [k ac] l IH]; intros b Hb;
    [ exact Hb | ].
  cbn [List.fold_left]. apply IH. apply ag_apply_cont_deps. exact Hb.
Qed.

Lemma ag_exn_handler (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  all_good a -> all_good (exn_handler_deps env h a).
Proof.
  intros H. unfold exn_handler_deps. destruct h as [[ | p rest] md hb];
    [ exact H | ].
  destruct (hm_is_exn_handler md); [ | exact H ].
  apply ag_cond_any_usage. apply ag_add; [ exact H | facts_tac ].
Qed.

Lemma post_traverse :
  (∀ e, plain_expr e = true -> ∀ env a,
     all_good a -> all_good (traverse env e a))
  ∧ (∀ h, plain_handler h = true -> ∀ env a,
       all_good a -> all_good (traverse_handler env h a)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> ∀ env a,
              all_good a -> all_good (traverse env e a))
           (fun h => plain_handler h = true -> ∀ env a,
              all_good a -> all_good (traverse_handler env h a))).
  - intros x kind d body IH Hp env a H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [_ Hb].
    cbn [traverse]. apply (IH Hb). apply ag_traverse_named. exact H.
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp env a H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [traverse]. apply (IH Hb). apply ag_exn_handler.
    exact (IHh Hh env a H).
  - intros handlers body IHh IH Hp env a H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    rewrite forallb_forall in Hhs. cbn [traverse]. apply (IH Hb).
    set (env' := add_rec_conts env handlers).
    clearbody env'. clear IH Hb. revert a H.
    induction handlers as [ | [k h] hs IHl]; intros a H; [ exact H | ].
    cbn [List.fold_left]. apply IHl.
    + intros k' h' Hin. apply (IHh k' h'). right. exact Hin.
    + intros x Hx. apply Hhs. right. exact Hx.
    + exact (IHh k h (or_introl eq_refl) (Hhs (k, h) (or_introl eq_refl))
               env' a H).
  - intros ap _ env a H. cbn [traverse]. exact (ag_traverse_apply env ap a H).
  - intros ac _ env a H. cbn [traverse]. exact (ag_apply_cont_deps env ac a H).
  - intros s arms _ env a H. cbn [traverse].
    exact (ag_traverse_switch env s arms a H).
  - intros _ env a H. exact H.
  - intros params md hb IH Hp env a H. cbn [plain_handler] in Hp.
    cbn [traverse_handler]. exact (IH Hp env a H).
Qed.

Lemma ag_traverse_code (env : traverse_env) (id : code_id) (c : code)
    (a : acc) :
  plain_expr (code_body c) = true -> all_good a ->
  all_good (traverse_code env id c a).
Proof.
  intros Hp H. destruct c as [params mc ret exn md body].
  cbn [traverse_code]. cbn [code_body] in Hp.
  destruct (lookup id (acc_code_deps a)) as [cd | ] eqn:L; [ | exact H ].
  pose proof (proj1 (proj2 (proj2 (proj2 H))) id cd (lookup_in _ _ _ L))
    as Hcd.
  assert (N1 : ~ Rp (cd_my_closure cd)) by (apply Hcd; left; reflexivity).
  apply (proj1 post_traverse body Hp).
  apply ag_add; [ exact H | ].
  intros g [<- | Hg]; [ good_tac | ].
  apply in_map_iff in Hg as ([q arg] & <- & Hc).
  assert (N2 : ~ Rp arg).
  { apply Hcd. right; right. apply in_or_app. left.
    exact (in_combine_r _ _ _ _ Hc). }
  good_tac.
Qed.

Lemma ag_traverse_bindings (env : traverse_env) (bs : list static_binding) :
  forallb plain_binding bs = true -> ∀ a, all_good a ->
  all_good (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros Hp a H; [ exact H | ].
  cbn [forallb] in Hp. apply andb_true_iff in Hp as [Hb Hbs].
  cbn [List.fold_left]. apply (IH Hbs).
  destruct b as [id c | id | s const]; cbn [traverse_binding];
    [ | exact H | exact H ].
  apply ag_traverse_code; [ exact Hb | exact H ].
Qed.

Lemma ag_apply_dep_facts (cds : finite_map code_dep) (d : apply_dep) :
  (∀ id cd, (id, cd) ∈ cds -> ∀ x, x ∈ cd_nonret cd -> ~ Rp x) ->
  ~ Rp (ad_apply_closure d) ->
  ∀ g, g ∈ apply_dep_facts cds d -> good Rp g.
Proof.
  intros Hcds Hcl g Hg. unfold apply_dep_facts in Hg.
  destruct (lookup (ad_apply_code_id d) cds) as [cd | ] eqn:L.
  - pose proof (Hcds _ _ (lookup_in _ _ _ L)) as Hcd.
    assert (N1 : ~ Rp (cd_known_arity_call_witness cd))
      by (apply Hcd; right; left; reflexivity).
    unfold alias_for_caller in Hg.
    destruct (ad_function_containing_apply_expr d);
      destruct Hg as [<- | [<- | []]]; good_tac.
  - destruct (ad_function_containing_apply_expr d);
      destruct Hg as [<- | [<- | []]]; good_tac.
Qed.

Lemma ag_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  (∀ id cd, (id, cd) ∈ cds -> ∀ x, x ∈ cd_nonret cd -> ~ Rp x) ->
  ~ Rp (cld_let_bound_name_of_the_closure d) ->
  all_good a -> all_good (add_closure_dep cds d a).
Proof.
  intros Hcds Hn H. unfold add_closure_dep.
  destruct (lookup (cld_closure_code_id d) cds) as [cd | ] eqn:L.
  - pose proof (Hcds _ _ (lookup_in _ _ _ L)) as Hcd.
    assert (N1 : ~ Rp (cd_known_arity_call_witness cd))
      by (apply Hcd; right; left; reflexivity).
    assert (N2 : ∀ w, w ∈ cd_unknown_arity_call_witnesses cd -> ~ Rp w)
      by (intros w Hw; apply Hcd; right; right; apply in_or_app; right;
          exact Hw).
    apply ag_add; [ exact H | ].
    intros g Hg. destruct Hg as [<- | [<- | Hg]]; [ good_tac | good_tac | ].
    destruct (cd_unknown_arity_call_witnesses cd) as [ | w ws] eqn:Ew;
      [ destruct Hg | ].
    destruct Hg as [<- | []].
    assert (Nw : ~ Rp w).
    { apply N2. first [ rewrite Ew; left; reflexivity | left; reflexivity ]. }
    good_tac.
  - destruct (ag_fresh a H) as [G0 N0].
    destruct (fresh a) as [w b] eqn:E. cbn [fst snd] in G0, N0.
    apply ag_add; [ exact G0 | facts_tac ].
Qed.

Lemma ag_resolve (syms : list symbol) (a : acc) :
  all_good a -> all_good (resolve_delayed_deps syms a).
Proof.
  intros H. pose proof H as (H1 & H2 & H3 & H4 & H5).
  unfold resolve_delayed_deps. cbv zeta.
  set (cds := acc_code_deps a) in *.
  set (b := add_facts _ a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ].
    intros g Hg. apply in_flat_map in Hg as (d & Hd & Hg).
    exact (ag_apply_dep_facts _ d H4 (H2 d Hd) g Hg). }
  assert (Hc : ∀ l c,
            (∀ d, d ∈ l -> ~ Rp (cld_let_bound_name_of_the_closure d)) ->
            all_good c ->
            all_good (List.fold_left (fun a d => add_closure_dep cds d a)
                        l c)).
  { induction l as [ | d l IH]; intros c Hl Hc; [ exact Hc | ].
    cbn [List.fold_left]. apply IH; [ intros d' Hd'; apply Hl; right;
                                       exact Hd' | ].
    apply ag_add_closure_dep; [ exact H4 | apply Hl; left; reflexivity
                              | exact Hc ]. }
  apply ag_add; [ apply Hc; [ exact H3 | exact Hb ] | facts_tac ].
Qed.

(* What follows the preparation of the code: the bodies of the code, the
   term, the [any_usage] of the toplevel return and the delayed facts. *)
Lemma post_tail (env : traverse_env) (body : expr) (bs : list static_binding)
    (a : acc) (r : node) (syms : list symbol) :
  forallb plain_binding bs = true -> plain_expr body = true -> all_good a ->
  all_good
    (resolve_delayed_deps syms
       (add_fact (Fact_any_usage r)
          (traverse env body
             (List.fold_left (fun a b => traverse_binding env b a) bs a)))).
Proof.
  intros Hbs Hb H. apply ag_resolve. apply ag_add; [ | facts_tac ].
  apply (proj1 post_traverse body Hb). apply ag_traverse_bindings;
    assumption.
Qed.

End Post.

(* ======================================================================== *)
(* The preparation of the code                                              *)
(* ======================================================================== *)

Lemma witness_deps_split (id : code_id) (returns : list node) (exn : node) :
  ∀ (l : list (list node * node)) (a : acc),
  ∃ L,
    acc_facts (unknown_arity_witness_deps id returns exn l a)
    = L ++ acc_facts a
    ∧ acc_code_deps (unknown_arity_witness_deps id returns exn l a)
      = acc_code_deps a
    ∧ acc_apply_deps (unknown_arity_witness_deps id returns exn l a)
      = acc_apply_deps a
    ∧ acc_closure_deps (unknown_arity_witness_deps id returns exn l a)
      = acc_closure_deps a
    ∧ (acc_next a <= acc_next (unknown_arity_witness_deps id returns exn l
      a))%positive
    ∧ (∀ g b k x, g ∈ L -> g = Fact_constructor b (Field_return_of_call k) x ->
         x ∈ returns ∨ x = exn
         ∨ ∃ m, x = Node_made m ∧ (acc_next a <= m)%positive
                ∧ (m < acc_next (unknown_arity_witness_deps id returns exn l
                                   a))%positive)
    ∧ (∀ g x, g ∈ L -> x ∈ restricted g -> not_made x ∨ x ∈ map snd l).
Proof.
  induction l as [ | [first w] rest IH]; intros a.
  - exists []. cbn. repeat split; try lia; intros ? ? ? ? [].
  - cbn [unknown_arity_witness_deps].
    set (L1 := map (fun '(i, p) => Fact_parameter w i p) (indexed first)
               ++ [Fact_constructor w Field_code_id_of_call_witness
                     (Node_code_id id)]).
    assert (R1 : ∀ g x, g ∈ L1 -> x ∈ restricted g -> not_made x).
    { intros g x Hg Hx. unfold L1 in Hg. apply in_app_or in Hg as [Hg | Hg].
      - apply in_map_iff in Hg as ([i p] & <- & _). destruct Hx.
      - destruct Hg as [<- | []]. destruct Hx as [<- | []].
        intros m; discriminate. }
    assert (C1 : ∀ g b k x, g ∈ L1 ->
               g <> Fact_constructor b (Field_return_of_call k) x).
    { intros g b k x Hg E. subst g. unfold L1 in Hg.
      apply in_app_or in Hg as [Hg | Hg].
      - apply in_map_iff in Hg as ([i p] & E & _). discriminate E.
      - destruct Hg as [E | []]. discriminate E. }
    destruct rest as [ | [first' w'] rest'].
    + set (L2 := Fact_constructor w (Field_return_of_call Exn) exn
                 :: map (fun '(i, r) =>
                           Fact_constructor w (Field_return_of_call (Normal i))
                             r)
                      (indexed returns)).
      exists (L2 ++ L1). cbn [add_facts acc_facts acc_code_deps acc_next
        acc_apply_deps acc_closure_deps].
      rewrite <- app_assoc.
      split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ]
        ].
      split; [ reflexivity | split; [ lia | split ] ].
      * intros g b k x Hg E. apply in_app_or in Hg as [Hg | Hg].
        -- destruct Hg as [<- | Hg].
           ++ injection E as _ _ <-. right; left; reflexivity.
           ++ apply in_map_iff in Hg as ([i r] & E' & Hr). subst g.
              injection E as _ _ <-. left.
              exact (in_combine_r _ _ _ _ Hr).
        -- exfalso. exact (C1 g b k x Hg E).
      * intros g x Hg Hx. apply in_app_or in Hg as [Hg | Hg];
          [ | left; exact (R1 g x Hg Hx) ].
        destruct Hg as [<- | Hg]; [ destruct Hx | ].
        apply in_map_iff in Hg as ([i r] & <- & _). destruct Hx.
    + destruct (fresh (add_facts L1 a)) as [v a2] eqn:Ev.
      assert (Hv : v = Node_made (acc_next a)
                   ∧ acc_next a2 = Pos.succ (acc_next a)
                   ∧ acc_facts a2 = L1 ++ acc_facts a
                   ∧ acc_code_deps a2 = acc_code_deps a
                   ∧ acc_apply_deps a2 = acc_apply_deps a
                   ∧ acc_closure_deps a2 = acc_closure_deps a).
      { unfold fresh in Ev. injection Ev as <- <-. cbn. repeat split. }
      destruct Hv as (-> & Hn2 & Hf2 & Hc2 & Ha2 & Hl2).
      set (L2 := [Fact_constructor w (Field_return_of_call (Normal 0))
                    (Node_made (acc_next a));
                  Fact_constructor (Node_made (acc_next a))
                    (Field_call_witness Unknown_arity_code_pointer) w']).
      set (a3 := add_facts L2 a2).
      destruct (IH a3) as (L3 & E3 & Ec3 & Ea3 & El3 & Hn3 & Hr3 & Hx3).
      exists (L3 ++ L2 ++ L1).
      rewrite E3, Ec3, Ea3, El3. cbn [a3 add_facts acc_facts acc_code_deps
        acc_apply_deps acc_closure_deps acc_next] in *.
      rewrite Hf2, Hc2, Ha2, Hl2.
      rewrite !app_assoc.
      split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ]
        ].
      split; [ reflexivity | split; [ lia | split ] ].
      * intros g b k x Hg E. rewrite <- !app_assoc in Hg.
        apply in_app_or in Hg as [Hg | Hg].
        -- destruct (Hr3 g b k x Hg E) as [Hx | [Hx | (m & -> & Hm1 & Hm2)]];
             [ left; exact Hx | right; left; exact Hx | ].
           right; right. exists m. split; [ reflexivity | lia ].
        -- apply in_app_or in Hg as [Hg | Hg].
           ++ destruct Hg as [<- | [<- | []]]; [ | discriminate E ].
              injection E as _ _ <-. right; right.
              exists (acc_next a). split; [ reflexivity | lia ].
           ++ exfalso. exact (C1 g b k x Hg E).
      * intros g x Hg Hx. rewrite <- !app_assoc in Hg.
        apply in_app_or in Hg as [Hg | Hg].
        -- destruct (Hx3 g x Hg Hx) as [H' | H']; [ left; exact H' | ].
           right. right. exact H'.
        -- apply in_app_or in Hg as [Hg | Hg];
             [ | left; exact (R1 g x Hg Hx) ].
           destruct Hg as [<- | [<- | []]]; cbn [restricted is_return_field]
             in Hx; [ destruct Hx | ].
           destruct Hx as [<- | []]. right. right. left. reflexivity.
Qed.

Lemma fresh_eq (a : acc) :
  fst (fresh a) = Node_made (acc_next a)
  ∧ acc_next (snd (fresh a)) = Pos.succ (acc_next a)
  ∧ acc_facts (snd (fresh a)) = acc_facts a
  ∧ acc_code_deps (snd (fresh a)) = acc_code_deps a
  ∧ acc_apply_deps (snd (fresh a)) = acc_apply_deps a
  ∧ acc_closure_deps (snd (fresh a)) = acc_closure_deps a.
Proof. repeat split. Qed.

Lemma known_split (id : code_id) (ps rs : list node) (x : node) (a : acc) :
  ∃ L,
    fst (create_known_arity_call_witness id ps rs x a) = Node_made (acc_next a)
    ∧ acc_facts (snd (create_known_arity_call_witness id ps rs x a))
      = L ++ acc_facts a
    ∧ acc_code_deps (snd (create_known_arity_call_witness id ps rs x a))
      = acc_code_deps a
    ∧ acc_apply_deps (snd (create_known_arity_call_witness id ps rs x a))
      = acc_apply_deps a
    ∧ acc_closure_deps (snd (create_known_arity_call_witness id ps rs x a))
      = acc_closure_deps a
    ∧ acc_next (snd (create_known_arity_call_witness id ps rs x a))
      = Pos.succ (acc_next a)
    ∧ (∀ g b k y, g ∈ L -> g = Fact_constructor b (Field_return_of_call k) y ->
         y ∈ rs ∨ y = x)
    ∧ (∀ g y, g ∈ L -> y ∈ restricted g -> not_made y).
Proof.
  unfold create_known_arity_call_witness. cbn [fresh fst snd].
  eexists. split; [ reflexivity | ]. cbn [add_facts acc_facts acc_code_deps
    acc_apply_deps acc_closure_deps acc_next].
  split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ] ].
  split; [ reflexivity | split; [ reflexivity | split ] ].
  - intros g b k y Hg E. subst g.
    repeat (apply in_app_or in Hg as [Hg | Hg]).
    + apply in_map_iff in Hg as ([i p] & E & _). discriminate E.
    + apply in_map_iff in Hg as ([i r] & E & Hr). injection E as _ _ <-.
      left. exact (in_combine_r _ _ _ _ Hr).
    + destruct Hg as [E | [E | []]];
        [ injection E as _ _ <-; right; reflexivity | discriminate E ].
  - intros g y Hg Hy. repeat (apply in_app_or in Hg as [Hg | Hg]).
    + apply in_map_iff in Hg as ([i p] & <- & _). destruct Hy.
    + apply in_map_iff in Hg as ([i r] & <- & _). destruct Hy.
    + destruct Hg as [<- | [<- | []]]; cbn in Hy; [ destruct Hy | ].
      destruct Hy as [<- | []]. intros m; discriminate.
Qed.

Lemma unknown_split (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  ∃ L q,
    (acc_next a <= q)%positive
    ∧ (q <= acc_next (snd (create_unknown_arity_call_witnesses id t ar ps rs
                             x a)))%positive
    ∧ (∀ w, w ∈ fst (create_unknown_arity_call_witnesses id t ar ps rs x a) ->
         ∃ m, w = Node_made m ∧ (acc_next a <= m)%positive
              ∧ (m < q)%positive)
    ∧ acc_facts (snd (create_unknown_arity_call_witnesses id t ar ps rs x a))
      = L ++ acc_facts a
    ∧ acc_code_deps (snd (create_unknown_arity_call_witnesses id t ar ps rs
                            x a))
      = acc_code_deps a
    ∧ acc_apply_deps (snd (create_unknown_arity_call_witnesses id t ar ps rs
                             x a))
      = acc_apply_deps a
    ∧ acc_closure_deps (snd (create_unknown_arity_call_witnesses id t ar ps
                               rs x a))
      = acc_closure_deps a
    ∧ (∀ g b k y, g ∈ L -> g = Fact_constructor b (Field_return_of_call k) y ->
         y ∈ rs ∨ y = x
         ∨ ∃ m, y = Node_made m ∧ (q <= m)%positive
                ∧ (m < acc_next (snd (create_unknown_arity_call_witnesses id t
                                        ar ps rs x a)))%positive)
    ∧ (∀ g y, g ∈ L -> y ∈ restricted g ->
         not_made y
         ∨ ∃ m, y = Node_made m ∧ (acc_next a <= m)%positive
                ∧ (m < q)%positive).
Proof.
  unfold create_unknown_arity_call_witnesses. destruct t.
  - unfold create_unknown_arity_tupled_call_witnesses.
    cbn [fresh fst snd add_facts acc_facts acc_code_deps acc_apply_deps
      acc_closure_deps acc_next].
    eexists. exists (Pos.succ (Pos.succ (Pos.succ (acc_next a)))).
    split; [ lia | split; [ lia | split ] ].
    { intros w [<- | []]. exists (acc_next a). split; [ reflexivity | lia ]. }
    split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ reflexivity | split ].
    + intros g b k y Hg E. subst g.
      repeat (apply in_app_or in Hg as [Hg | Hg]).
      * apply in_map_iff in Hg as ([i r] & E & Hr). injection E as _ _ <-.
        left. exact (in_combine_r _ _ _ _ Hr).
      * destruct Hg as [E | [E | [E | []]]];
          [ injection E as _ _ <-; right; left; reflexivity
          | discriminate E | discriminate E ].
      * apply in_map_iff in Hg as ([i p] & E & _). discriminate E.
      * destruct Hg as [E | [E | []]]; discriminate E.
    + intros g y Hg Hy. repeat (apply in_app_or in Hg as [Hg | Hg]).
      * apply in_map_iff in Hg as ([i r] & <- & _). destruct Hy.
      * destruct Hg as [<- | [<- | [<- | []]]]; cbn in Hy;
          [ destruct Hy | | destruct Hy ].
        destruct Hy as [<- | []]. left. intros m; discriminate.
      * apply in_map_iff in Hg as ([i p] & <- & _). cbn in Hy.
        destruct Hy as [<- | []]. right.
        exists (Pos.succ (acc_next a)). split; [ reflexivity | lia ].
      * destruct Hg as [<- | [<- | []]]; cbn in Hy; [ | destruct Hy ].
        destruct Hy as [<- | []]. right.
        exists (Pos.succ (acc_next a)). split; [ reflexivity | lia ].
  - unfold create_unknown_arity_non_tupled_call_witnesses.
    set (n := length _).
    destruct (AW.fresh_list_spec n a) as (F1 & C1 & A1 & L1 & N1 & X1).
    destruct (fresh_list n a) as [ws a1] eqn:E1. cbn [fst snd] in *.
    set (l := combine _ ws).
    destruct (witness_deps_split id rs x l a1)
      as (L & Fd & Cd & Ad & Ld & Nd & Rd & Xd).
    exists L, (acc_next a1).
    split; [ exact N1 | split; [ exact Nd | split ] ].
    { intros w Hw. destruct (X1 w Hw) as (m & -> & Hm1 & Hm2).
      exists m. auto. }
    rewrite Fd, Cd, Ad, Ld, F1, C1, A1, L1.
    split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ reflexivity | split ].
    + intros g b k y Hg E. exact (Rd g b k y Hg E).
    + intros g y Hg Hy. destruct (Xd g y Hg Hy) as [H | H];
        [ left; exact H | right ].
      apply in_map_iff in H as ([gr w] & <- & Hin). cbn [snd].
      exact (X1 w (in_combine_r _ _ _ _ Hin)).
Qed.

Lemma prepare_code_split (id : code_id) (c : code) (a : acc) :
  ∃ L cd p0 q,
    acc_facts (prepare_code id c a) = L ++ acc_facts a
    ∧ acc_code_deps (prepare_code id c a) = (id, cd) :: acc_code_deps a
    ∧ acc_apply_deps (prepare_code id c a) = acc_apply_deps a
    ∧ acc_closure_deps (prepare_code id c a) = acc_closure_deps a
    ∧ (acc_next a <= p0)%positive ∧ (p0 < q)%positive
    ∧ (q <= acc_next (prepare_code id c a))%positive
    ∧ (∀ g b k x, g ∈ L -> g = Fact_constructor b (Field_return_of_call k) x ->
         ∃ m, x = Node_made m
              ∧ ((acc_next a <= m)%positive ∧ (m < p0)%positive
                 ∨ (q <= m)%positive
                   ∧ (m < acc_next (prepare_code id c a))%positive))
    ∧ (∀ g x, g ∈ L -> x ∈ restricted g ->
         not_made x
         ∨ ∃ m, x = Node_made m ∧ (p0 <= m)%positive ∧ (m < q)%positive)
    ∧ (∀ x, x ∈ cd_nonret cd ->
         ∃ m, x = Node_made m ∧ (p0 <= m)%positive ∧ (m < q)%positive).
Proof.
  unfold prepare_code.
  destruct (AW.fresh_list_spec (length (code_result_kinds c)) a)
    as (F1 & C1 & A1 & L1 & N1 & X1).
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs a1] eqn:E1.
  cbn [fst snd] in *.
  destruct (fresh_eq a1) as (W2 & N2 & F2 & C2 & A2 & L2).
  destruct (fresh a1) as [ex a2] eqn:E2. cbn [fst snd] in *.
  destruct (fresh_eq a2) as (W3 & N3 & F3 & C3 & A3 & L3).
  destruct (fresh a2) as [mc a3] eqn:E3. cbn [fst snd] in *.
  destruct (AW.fresh_list_spec (length (code_params_kinds c)) a3)
    as (F4 & C4 & A4 & L4 & N4 & X4).
  destruct (fresh_list (length (code_params_kinds c)) a3) as [ps a4] eqn:E4.
  cbn [fst snd] in *.
  destruct (known_split id ps rs ex a4)
    as (Lk & Wk & Fk & Ck & Ak & Lk' & Nk & Rk & Xk).
  destruct (create_known_arity_call_witness id ps rs ex a4) as [kw a5]
    eqn:E5. cbn [fst snd] in *.
  destruct (unknown_split id (code_is_tupled c) (code_params_arity c) ps rs
              ex a5)
    as (Lu & q & Q1 & Q2 & Wu & Fu & Cu & Au & Lu' & Ru & Xu).
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs ex a5) as [uw a6] eqn:E6.
  cbn [fst snd] in *.
  eexists (Fact_any_source (Node_code_id id) :: Lu ++ Lk), _, (acc_next a2), q.
  cbn [add_code_dep add_fact add_facts acc_facts acc_code_deps acc_apply_deps
    acc_closure_deps acc_next cd_nonret cd_my_closure
    cd_known_arity_call_witness cd_params cd_unknown_arity_call_witnesses].
  rewrite Fu, Fk, F4, F3, F2, F1, Cu, Ck, C4, C3, C2, C1, Au, Ak, A4, A3, A2,
    A1, Lu', Lk', L4, L3, L2, L1.
  subst ex mc kw.
  split; [ cbn [app]; rewrite ?app_assoc; reflexivity | ].
  split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ] ].
  split; [ lia | split; [ lia | split; [ lia | split; [ | split ] ] ] ].
  - intros g b k x Hg E. destruct Hg as [<- | Hg]; [ discriminate E | ].
    apply in_app_or in Hg as [Hg | Hg].
    + destruct (Ru g b k x Hg E) as [Hx | [Hx | (m & -> & Hm1 & Hm2)]].
      * destruct (X1 x Hx) as (m & -> & Hm1 & Hm2). exists m.
        split; [ reflexivity | left; lia ].
      * subst x. exists (acc_next a1). split; [ reflexivity | left; lia ].
      * exists m. split; [ reflexivity | right; lia ].
    + destruct (Rk g b k x Hg E) as [Hx | Hx].
      * destruct (X1 x Hx) as (m & -> & Hm1 & Hm2). exists m.
        split; [ reflexivity | left; lia ].
      * subst x. exists (acc_next a1). split; [ reflexivity | left; lia ].
  - intros g x Hg Hx. destruct Hg as [<- | Hg]; [ destruct Hx | ].
    apply in_app_or in Hg as [Hg | Hg].
    + destruct (Xu g x Hg Hx) as [H | (m & -> & Hm1 & Hm2)];
        [ left; exact H | right ].
      exists m. split; [ reflexivity | lia ].
    + left. exact (Xk g x Hg Hx).
  - intros x Hx. destruct Hx as [<- | [<- | Hx]].
    + exists (acc_next a2). split; [ reflexivity | lia ].
    + exists (acc_next a4). split; [ reflexivity | lia ].
    + apply in_app_or in Hx as [Hx | Hx].
      * destruct (X4 x Hx) as (m & -> & Hm1 & Hm2). exists m.
        split; [ reflexivity | lia ].
      * destruct (Wu x Hx) as (m & -> & Hm1 & Hm2). exists m.
        split; [ reflexivity | lia ].
Qed.

Definition pinv (Rp : node -> Prop) (a : acc) : Prop :=
  (∀ x, Rp x -> ∃ m, x = Node_made m ∧ (m < acc_next a)%positive)
  ∧ (∀ g, g ∈ acc_facts a -> good Rp g)
  ∧ (∀ g x, g ∈ acc_facts a -> x ∈ restricted g -> made_lt x (acc_next a))
  ∧ (∀ id cd, (id, cd) ∈ acc_code_deps a -> ∀ x, x ∈ cd_nonret cd ->
       ~ Rp x ∧ made_lt x (acc_next a))
  ∧ acc_apply_deps a = [] ∧ acc_closure_deps a = [].

Lemma pinv_prepare_code (Rp : node -> Prop) (id : code_id) (c : code)
    (a : acc) :
  pinv Rp a -> ∃ Rp', pinv Rp' (prepare_code id c a).
Proof.
  intros (P1 & P2 & P3 & P4 & P5 & P6).
  destruct (prepare_code_split id c a)
    as (L & cd & p0 & q & EF & EC & EA & EL & H0 & H1 & H2 & HR & HX & HN).
  set (a' := prepare_code id c a) in *.
  set (Rs := fun x => ∃ m, x = Node_made m
               ∧ ((acc_next a <= m)%positive ∧ (m < p0)%positive
                  ∨ (q <= m)%positive ∧ (m < acc_next a')%positive)).
  exists (fun x => Rp x ∨ Rs x).
  assert (NRs_lt : ∀ x, made_lt x (acc_next a) -> ~ Rs x).
  { intros x Hx (m & -> & Hm). specialize (Hx m eq_refl). lia. }
  assert (NRp_ge : ∀ m, (acc_next a <= m)%positive -> ~ Rp (Node_made m)).
  { intros m Hm Hx. destruct (P1 _ Hx) as (m' & E & Hlt). injection E as <-.
    lia. }
  assert (NRp_nm : ∀ x, not_made x -> ~ Rp x).
  { intros x Hx Hr. destruct (P1 _ Hr) as (m & -> & _).
    exact (Hx m eq_refl). }
  assert (NRs_nm : ∀ x, not_made x -> ~ Rs x).
  { intros x Hx (m & -> & _). exact (Hx m eq_refl). }
  assert (NR_mid : ∀ m, (p0 <= m)%positive -> (m < q)%positive ->
            ~ (Rp (Node_made m) ∨ Rs (Node_made m))).
  { intros m Hm1 Hm2 [Hr | (m' & E & Hm')];
      [ apply (NRp_ge m); [ lia | exact Hr ] | injection E as <-; lia ]. }
  split; [ | split; [ | split; [ | split; [ | split ] ] ] ].
  - intros x [Hx | (m & -> & Hm)].
    + destruct (P1 x Hx) as (m & -> & Hm). exists m.
      split; [ reflexivity | lia ].
    + exists m. split; [ reflexivity | lia ].
  - intros g Hg. rewrite EF in Hg. apply in_app_or in Hg as [Hg | Hg].
    + split.
      * intros b k x E. right. exact (HR g b k x Hg E).
      * intros x Hx. destruct (HX g x Hg Hx) as [Hn | (m & -> & Hm1 & Hm2)].
        -- intros [Hr | Hr]; [ exact (NRp_nm x Hn Hr) | exact (NRs_nm x Hn Hr)
          ].
        -- exact (NR_mid m Hm1 Hm2).
    + destruct (P2 g Hg) as [G1 G2]. split.
      * intros b k x E. left. exact (G1 b k x E).
      * intros x Hx [Hr | Hr]; [ exact (G2 x Hx Hr) | ].
        exact (NRs_lt x (P3 g x Hg Hx) Hr).
  - intros g x Hg Hx m Em. rewrite EF in Hg.
    apply in_app_or in Hg as [Hg | Hg].
    + destruct (HX g x Hg Hx) as [Hn | (m' & E & Hm1 & Hm2)];
        [ exact (False_ind _ (Hn m Em)) | ].
      rewrite Em in E. injection E as <-. lia.
    + specialize (P3 g x Hg Hx m Em). lia.
  - intros id' cd' Hin x Hx. rewrite EC in Hin. destruct Hin as [E | Hin].
    + injection E as <- <-. destruct (HN x Hx) as (m & -> & Hm1 & Hm2).
      split; [ exact (NR_mid m Hm1 Hm2)
             | intros m' E; injection E as <-; lia ].
    + destruct (P4 id' cd' Hin x Hx) as [Hn Hlt]. split.
      * intros [Hr | Hr]; [ exact (Hn Hr) | exact (NRs_lt x Hlt Hr) ].
      * intros m Em. specialize (Hlt m Em). lia.
  - rewrite EA. exact P5.
  - rewrite EL. exact P6.
Qed.

Lemma pinv_prepare_bindings (bs : list static_binding) :
  ∀ Rp a, pinv Rp a ->
  ∃ Rp', pinv Rp' (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros Rp a H; [ exists Rp; exact H | ].
  cbn [List.fold_left].
  destruct b as [id c | id | s const]; cbn [prepare_binding].
  - destruct (pinv_prepare_code Rp id c a H) as (Rp' & H').
    exact (IH Rp' _ H').
  - exact (IH Rp a H).
  - exact (IH Rp a H).
Qed.

Lemma pinv_all_good (Rp : node -> Prop) (a : acc) :
  pinv Rp a -> all_good Rp (acc_next a) a.
Proof.
  intros (P1 & P2 & P3 & P4 & P5 & P6).
  split; [ exact P2 | split; [ | split; [ | split; [ | lia ] ] ] ].
  - intros d Hd. rewrite P5 in Hd. destruct Hd.
  - intros d Hd. rewrite P6 in Hd. destruct Hd.
  - intros id cd Hin x Hx. exact (proj1 (P4 id cd Hin x Hx)).
Qed.

Lemma static_fold_plain (env : traverse_env) (bs : list static_binding) :
  ∀ a, forallb plain_binding bs = true ->
  List.fold_left (fun a b => traverse_static_binding env b a) bs a = a.
Proof.
  induction bs as [ | b bs IH]; intros a Hp; [ reflexivity | ].
  cbn [forallb] in Hp. apply andb_true_iff in Hp as [Hb Hbs].
  cbn [List.fold_left].
  destruct b as [id c | id | s const]; cbn [traverse_static_binding];
    [ exact (IH a Hbs) | exact (IH a Hbs) | discriminate Hb ].
Qed.

(* ======================================================================== *)
(* The unit                                                                 *)
(* ======================================================================== *)

Lemma unit_good (env : traverse_env) (e : expr) (a : acc) (r : node)
    (syms : list symbol) :
  plain_unit e = true -> pinv (fun _ => False) a ->
  ∃ Rp, ∀ g,
    g ∈ acc_facts (resolve_delayed_deps syms
                     (add_fact (Fact_any_usage r) (traverse env e a))) ->
    good Rp g.
Proof.
  intros Hpu P.
  assert (HF : ∀ x, (fun _ : node => False) x ->
            ∃ m, x = Node_made m ∧ (m < acc_next a)%positive)
    by (intros x []).
  destruct e as [x k d body | bindings body | k h body | hs body | ap | ac
                | s arms | ];
    try (exists (fun _ => False); intros g Hg;
         exact (proj1 (post_tail (fun _ => False) (acc_next a) HF env _ []
                         a r syms eq_refl Hpu (pinv_all_good _ a P)) g Hg)).
  cbn [plain_unit] in Hpu. apply andb_true_iff in Hpu as [Hpu Hb].
  apply andb_true_iff in Hpu as [Hbs _].
  cbn [traverse]. destruct (pinv_prepare_bindings bindings _ a P)
    as (Rp & HP).
  rewrite (static_fold_plain env bindings _ Hbs).
  exists Rp. intros g Hg.
  exact (proj1 (post_tail Rp _ (proj1 HP) env body bindings _ r syms Hbs Hb
                  (pinv_all_good _ _ HP)) g Hg).
Qed.

Theorem plain_unit_isolated (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  plain_unit e = true -> returns_isolated (traverse_unit flag u e) = true.
Proof.
  intros Hpu.
  rewrite FlambdaReaperCallingConventions.traverse_unit_acc_facts.
  unfold FlambdaReaperCallingConventions.traverse_unit_acc. cbv zeta.
  set (a1 := add_fact (Fact_any_source Node_all_constants) empty_acc).
  destruct (fresh_eq a1) as (W2 & N2 & F2 & C2 & A2 & L2).
  destruct (fresh a1) as [r a2] eqn:E2. cbn [fst snd] in *.
  destruct (fresh_eq a2) as (W3 & N3 & F3 & C3 & A3 & L3).
  destruct (fresh a2) as [ex a3] eqn:E3. cbn [fst snd] in *.
  cbv beta iota zeta.
  set (a4 := add_fact (Fact_any_usage ex) a3).
  assert (P4 : pinv (fun _ => False) a4).
  { split; [ intros x [] | split; [ | split; [ | split; [ | split ] ] ] ].
    - intros g Hg. cbn [a4 add_fact add_facts acc_facts] in Hg.
      rewrite F3, F2 in Hg. cbn in Hg.
      destruct Hg as [<- | [<- | []]];
        (split; [ intros ? ? ? E; discriminate E | intros y _ [] ]).
    - intros g y Hg Hy. cbn [a4 add_fact add_facts acc_facts] in Hg.
      rewrite F3, F2 in Hg. cbn in Hg.
      destruct Hg as [<- | [<- | []]]; destruct Hy.
    - intros id cd Hin. cbn [a4 add_fact add_facts acc_code_deps] in Hin.
      rewrite C3, C2 in Hin. destruct Hin.
    - cbn [a4 add_fact add_facts acc_apply_deps]. rewrite A3, A2.
      reflexivity.
    - cbn [a4 add_fact add_facts acc_closure_deps]. rewrite L3, L2.
      reflexivity. }
  match goal with
  | |- returns_isolated (facts_of_list (acc_facts (resolve_delayed_deps ?syms
         (add_fact _ (traverse ?env e a4))))) = true =>
    destruct (unit_good env e a4 r syms Hpu P4) as (Rp & Hg)
  end.
  exact (isolated_of_good Rp _ Hg).
Qed.
